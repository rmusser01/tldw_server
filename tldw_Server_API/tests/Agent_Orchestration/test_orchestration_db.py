"""Tests for Orchestration SQLite persistence."""

import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier, Event, current_thread

import pytest

from tldw_Server_API.app.core.Agent_Orchestration.models import RunStatus, TaskStatus
from tldw_Server_API.app.core.DB_Management import Orchestration_DB
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import (
    InvalidTransitionError,
    OrchestrationDB,
    OrchestrationNotFoundError,
)


@pytest.fixture
def db():
    with tempfile.TemporaryDirectory() as tmp:
        instance = OrchestrationDB(user_id=1, db_dir=tmp)
        yield instance
        instance.close()


def test_stale_retriage_cannot_overwrite_dispatch(tmp_path, monkeypatch):
    with closing(OrchestrationDB(1, tmp_path)) as owner:
        project = owner.create_project("Project")
        task = owner.create_task(project.id, "Task")
        owner.transition_task(task.id, TaskStatus.IN_PROGRESS)
        owner.transition_task(task.id, TaskStatus.TRIAGE)

        ready = Barrier(2, timeout=5)
        dispatched = Event()
        now_iso = Orchestration_DB._now_iso

        def before_write():
            ready.wait()
            if current_thread().name.startswith("retriage"):
                assert dispatched.wait(5)  # nosec B101
            return now_iso()

        def transition(target):
            with closing(OrchestrationDB(1, tmp_path)) as worker:
                return worker.transition_task(task.id, target)

        monkeypatch.setattr(Orchestration_DB, "_now_iso", before_write)
        with (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="dispatch") as dispatch_pool,
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="retriage") as triage_pool,
        ):
            dispatch = dispatch_pool.submit(transition, TaskStatus.IN_PROGRESS)
            retriage = triage_pool.submit(transition, TaskStatus.TODO)
            try:
                assert dispatch.result(timeout=8).status == TaskStatus.IN_PROGRESS  # nosec B101
            finally:
                dispatched.set()
            with pytest.raises(InvalidTransitionError):
                retriage.result(timeout=8)

        assert owner.get_task(task.id).status == TaskStatus.IN_PROGRESS  # nosec B101


def test_review_history_preserves_unlinked_votes_on_upgrade(tmp_path):
    with closing(sqlite3.connect(tmp_path / "orchestration.db")) as conn, conn:
        conn.executescript(Orchestration_DB._SCHEMA_V1_SQL)
        conn.execute("INSERT INTO projects(name,user_id,created_at) VALUES ('project',1,'then')")
        conn.execute("INSERT INTO tasks(project_id,title,user_id,created_at) VALUES (1,'task',1,'then')")
        conn.execute(
            "INSERT INTO reviews(task_id,approved,feedback,reviewer,created_at) VALUES (1,0,'old','codex','then')"
        )
        conn.execute("PRAGMA user_version=1")

    with closing(OrchestrationDB(1, tmp_path)) as store:
        reviews, by_run = store.review_history(1)
        assert reviews == [
            {"id": 1, "task_id": 1, "approved": False, "feedback": "old", "reviewer": "codex", "created_at": "then"}
        ]
        assert by_run == {}


def test_review_history_indexes_multiple_reviewers_in_one_read(db):
    project = db.create_project("Project")
    task = db.create_task(project.id, "Task", max_review_attempts=12)
    db.transition_task(task.id, TaskStatus.IN_PROGRESS)
    ids = []
    for attempt in range(12):
        reviewer = f"agent-{attempt % 3}"
        db.transition_task(task.id, TaskStatus.REVIEW)
        run = db.begin_review(task.id, review_count=attempt, agent_type=reviewer)
        db.complete_run(run.id)
        db.submit_review(task.id, attempt == 11, str(attempt), reviewer, run_id=run.id)
        ids.append(run.id)

    statements = []
    conn = db._get_conn()
    conn.set_trace_callback(statements.append)
    try:
        reviews, by_run = db.review_history(task.id)
    finally:
        conn.set_trace_callback(None)
    assert len([sql for sql in statements if "FROM reviews" in sql]) == 1
    assert [by_run[i] for i in ids] == reviews
    assert [review["feedback"] for review in reviews] == list(map(str, range(12)))


def test_review_link_conflicts_roll_back_task_transition(db):
    project = db.create_project("Project")
    task = db.create_task(project.id, "Task")
    other = db.create_task(project.id, "Other")
    db.transition_task(task.id, TaskStatus.IN_PROGRESS)
    db.transition_task(task.id, TaskStatus.REVIEW)
    wrong = db.create_run(other.id, agent_type="codex")
    db.complete_run(wrong.id)
    run = db.begin_review(task.id, review_count=0, agent_type="codex")
    db.complete_run(run.id)
    for invalid_id, reviewer in [(wrong.id, "codex"), (run.id, "other")]:
        with pytest.raises(Orchestration_DB.OrchestrationConflictError):
            db.submit_review(task.id, True, reviewer=reviewer, run_id=invalid_id)
    db.submit_review(task.id, False, reviewer="codex", run_id=run.id)
    db.transition_task(task.id, TaskStatus.REVIEW)
    with pytest.raises(Orchestration_DB.OrchestrationConflictError):
        db.submit_review(task.id, True, reviewer="codex", run_id=run.id)
    assert db.get_task(task.id).status == TaskStatus.REVIEW
    assert db.get_task(task.id).review_count == 1
    assert len(db.list_reviews(task.id)) == 1


def test_review_rollback_keeps_task_eligible_for_another_vote(db):
    project = db.create_project("Project")
    task = db.create_task(project.id, "Task")
    db.transition_task(task.id, TaskStatus.IN_PROGRESS)
    db.transition_task(task.id, TaskStatus.REVIEW)
    with closing(sqlite3.connect(db._db_path)) as conn:
        conn.execute(
            "CREATE TRIGGER reject_review BEFORE INSERT ON reviews "
            "BEGIN SELECT RAISE(ABORT, 'injected review write failure'); END"
        )
        conn.commit()
        with pytest.raises(sqlite3.IntegrityError, match="injected review write failure"):
            db.submit_review(task.id, True)
        with closing(OrchestrationDB(1, db._db_dir)) as observer:
            saved = observer.get_task(task.id)
            assert (saved.status, saved.review_count, observer.list_reviews(task.id)) == (  # nosec B101
                TaskStatus.REVIEW, 0, [],
            )
        assert not db._get_conn().in_transaction  # nosec B101
        conn.execute("DROP TRIGGER reject_review")
        conn.commit()

    assert db.submit_review(task.id, True).status == TaskStatus.COMPLETE  # nosec B101


def test_failed_review_transition_keeps_the_producer_run_active(db):
    project = db.create_project("Project")
    task = db.create_task(project.id, "Task")
    _, run = db.begin_dispatch(task.id)
    db.update_run_session_id(run.id, "producer")
    with closing(sqlite3.connect(db._db_path)) as conn:
        conn.execute(
            "CREATE TRIGGER reject_task_status BEFORE UPDATE OF status ON tasks "
            "WHEN NEW.status = 'review' BEGIN SELECT RAISE(ABORT, 'injected task write failure'); END"
        )
        conn.commit()
        with pytest.raises(sqlite3.IntegrityError, match="injected task write failure"):
            db.finish_dispatch(run.id, result_summary="Ready")
        with closing(OrchestrationDB(1, db._db_dir)) as observer:
            assert observer.has_running_run(task.id)  # nosec B101
            assert observer.get_task(task.id).status == TaskStatus.IN_PROGRESS  # nosec B101
        conn.execute("DROP TRIGGER reject_task_status")
        conn.commit()

    assert db.finish_dispatch(run.id, result_summary="Ready").status == TaskStatus.REVIEW  # nosec B101
    assert db.list_runs(task.id)[0].status == RunStatus.COMPLETED  # nosec B101


def test_in_progress_task_without_rejected_review_cannot_be_redispatched(db):
    project = db.create_project("Project")
    task = db.create_task(project.id, "Task")
    db.transition_task(task.id, TaskStatus.IN_PROGRESS)

    with pytest.raises(InvalidTransitionError, match="no reviewed revision"):
        db.begin_dispatch(task.id)
    assert db.list_runs(task.id) == []  # nosec B101


class TestProjectCRUD:
    def test_create_and_get_project(self, db):
        project = db.create_project(name="Test Project", description="A test")
        assert project.id > 0
        assert project.name == "Test Project"
        fetched = db.get_project(project.id)
        assert fetched is not None
        assert fetched.name == "Test Project"

    def test_list_projects(self, db):
        db.create_project(name="P1")
        db.create_project(name="P2")
        projects = db.list_projects()
        assert len(projects) == 2

    def test_delete_project_cascades(self, db):
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1")
        db.create_run(t.id)
        assert db.delete_project(p.id) is True
        assert db.get_project(p.id) is None
        assert db.get_task(t.id) is None

    def test_delete_nonexistent(self, db):
        assert db.delete_project(999) is False


class TestTaskCRUD:
    def test_create_task_with_dependency(self, db):
        p = db.create_project(name="P1")
        t1 = db.create_task(p.id, title="T1")
        t2 = db.create_task(p.id, title="T2", dependency_id=t1.id)
        assert t2.dependency_id == t1.id

    def test_create_task_invalid_project(self, db):
        with pytest.raises(ValueError, match="not found"):
            db.create_task(999, title="T1")

    def test_create_task_invalid_dependency(self, db):
        p = db.create_project(name="P1")
        with pytest.raises(ValueError, match="not found"):
            db.create_task(p.id, title="T1", dependency_id=999)

    def test_transition_task(self, db):
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1")
        updated = db.transition_task(t.id, TaskStatus.IN_PROGRESS)
        assert updated.status == TaskStatus.IN_PROGRESS

    def test_invalid_transition_raises(self, db):
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1")
        with pytest.raises(ValueError, match="Invalid transition"):
            db.transition_task(t.id, TaskStatus.COMPLETE)

    def test_check_dependency_ready(self, db):
        p = db.create_project(name="P1")
        t1 = db.create_task(p.id, title="T1")
        t2 = db.create_task(p.id, title="T2", dependency_id=t1.id)
        assert db.check_dependency_ready(t2.id) is False
        db.transition_task(t1.id, TaskStatus.IN_PROGRESS)
        db.transition_task(t1.id, TaskStatus.REVIEW)
        db.transition_task(t1.id, TaskStatus.COMPLETE)
        assert db.check_dependency_ready(t2.id) is True

    def test_check_dependency_ready_no_dep(self, db):
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1")
        assert db.check_dependency_ready(t.id) is True

    def test_list_tasks_filter_status(self, db):
        p = db.create_project(name="P1")
        db.create_task(p.id, title="T1")
        t2 = db.create_task(p.id, title="T2")
        db.transition_task(t2.id, TaskStatus.IN_PROGRESS)
        tasks = db.list_tasks(p.id, status=TaskStatus.IN_PROGRESS)
        assert len(tasks) == 1
        assert tasks[0].title == "T2"

    def test_cycle_detection_simple(self, db):
        """A->B->C chain is valid (no cycle)."""
        p = db.create_project(name="P1")
        t1 = db.create_task(p.id, title="A")
        t2 = db.create_task(p.id, title="B", dependency_id=t1.id)
        t3 = db.create_task(p.id, title="C", dependency_id=t2.id)
        assert t3.dependency_id == t2.id

    def test_create_task_with_metadata(self, db):
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1", metadata={"key": "value"})
        assert t.metadata == {"key": "value"}
        fetched = db.get_task(t.id)
        assert fetched.metadata == {"key": "value"}

    def test_transition_nonexistent_task_raises(self, db):
        with pytest.raises(ValueError, match="not found"):
            db.transition_task(999, TaskStatus.IN_PROGRESS)


class TestRunCRUD:
    def test_create_and_complete_run(self, db):
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1")
        run = db.create_run(t.id, agent_type="claude_code", session_id="sess-1")
        assert run.status == RunStatus.RUNNING
        completed = db.complete_run(run.id, result_summary="done", token_usage={"input_tokens": 100})
        assert completed.status == RunStatus.COMPLETED
        assert completed.result_summary == "done"
        assert completed.token_usage == {"input_tokens": 100}

    def test_fail_run(self, db):
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1")
        run = db.create_run(t.id)
        failed = db.fail_run(run.id, error="something broke")
        assert failed.status == RunStatus.FAILED
        assert failed.error == "something broke"

    def test_list_runs(self, db):
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1")
        first = db.create_run(t.id)
        db.complete_run(first.id)
        db.create_run(t.id)
        runs = db.list_runs(t.id)
        assert len(runs) == 2

    def test_create_run_rejects_duplicate_running_run(self, db):
        """The DB facade should reject duplicate running runs for one task."""
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1")
        db.create_run(t.id)

        with pytest.raises(InvalidTransitionError, match="running run"):
            db.create_run(t.id)

    def test_running_run_uniqueness_is_enforced_by_database(self, db):
        """The SQLite partial index should enforce the active-run invariant."""
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1")
        db.create_run(t.id, agent_type="codex", session_id="session-1")

        with pytest.raises(sqlite3.IntegrityError):
            db._get_conn().execute(
                "INSERT INTO runs (task_id, session_id, status, agent_type, started_at) " "VALUES (?, ?, ?, ?, ?)",
                (
                    t.id,
                    "session-2",
                    RunStatus.RUNNING.value,
                    "codex",
                    "2026-06-24T00:00:00+00:00",
                ),
            )

    def test_has_running_run_tracks_active_status(self, db):
        """has_running_run should only be true while the run is active."""
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1")

        assert db.has_running_run(t.id) is False
        run = db.create_run(t.id)
        assert db.has_running_run(t.id) is True
        db.complete_run(run.id)
        assert db.has_running_run(t.id) is False

    def test_terminal_run_cannot_be_rewritten(self, db):
        """Terminal completed runs should not be rewritten as failed."""
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1")
        run = db.create_run(t.id)
        db.complete_run(run.id)

        with pytest.raises(InvalidTransitionError, match="completed to failed"):
            db.fail_run(run.id, error="late failure")

    def test_missing_run_update_raises_not_found(self, db):
        """Completing a missing run should raise a deterministic not-found error."""
        with pytest.raises(OrchestrationNotFoundError, match="Run 999 not found"):
            db.complete_run(999)

    def test_missing_run_session_update_raises_not_found(self, db):
        """Attaching a session to a missing run should raise not-found."""
        with pytest.raises(OrchestrationNotFoundError, match="Run 999 not found"):
            db.update_run_session_id(999, "session-999")


class TestReviewerGate:
    def test_submit_review_approved(self, db):
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1", reviewer_agent_type="reviewer")
        db.transition_task(t.id, TaskStatus.IN_PROGRESS)
        db.transition_task(t.id, TaskStatus.REVIEW)
        result = db.submit_review(t.id, approved=True, feedback="LGTM")
        assert result.status == TaskStatus.COMPLETE
        reviews = db.list_reviews(t.id)
        assert len(reviews) == 1
        assert reviews[0]["feedback"] == "LGTM"

    def test_submit_review_rejected_back_to_inprogress(self, db):
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1", max_review_attempts=3)
        db.transition_task(t.id, TaskStatus.IN_PROGRESS)
        db.transition_task(t.id, TaskStatus.REVIEW)
        result = db.submit_review(t.id, approved=False, feedback="Needs work")
        assert result.status == TaskStatus.IN_PROGRESS
        assert result.review_count == 1

    def test_submit_review_rejected_triage(self, db):
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1", max_review_attempts=1)
        db.transition_task(t.id, TaskStatus.IN_PROGRESS)
        db.transition_task(t.id, TaskStatus.REVIEW)
        result = db.submit_review(t.id, approved=False, feedback="Still bad")
        assert result.status == TaskStatus.TRIAGE

    def test_submit_review_not_in_review_raises(self, db):
        p = db.create_project(name="P1")
        t = db.create_task(p.id, title="T1")
        with pytest.raises(ValueError, match="not in review"):
            db.submit_review(t.id, approved=True)


class TestProjectSummary:
    def test_get_project_summary(self, db):
        p = db.create_project(name="P1")
        db.create_task(p.id, title="T1")
        t2 = db.create_task(p.id, title="T2")
        db.transition_task(t2.id, TaskStatus.IN_PROGRESS)
        summary = db.get_project_summary(p.id)
        assert summary["total_tasks"] == 2
        assert summary["status_counts"]["todo"] == 1
        assert summary["status_counts"]["inprogress"] == 1


class TestUserScoping:
    """Regression tests for shared-database user ownership scoping."""

    def test_shared_db_project_task_run_and_review_methods_are_user_scoped(self):
        """Project, task, run, and review operations should not cross user ids."""
        with tempfile.TemporaryDirectory() as tmp:
            db1 = OrchestrationDB(user_id=1, db_dir=tmp)
            db2 = OrchestrationDB(user_id=2, db_dir=tmp)
            try:
                project = db1.create_project(name="P1")
                task = db1.create_task(project.id, title="T1")
                db1.transition_task(task.id, TaskStatus.IN_PROGRESS)
                run = db1.create_run(task.id)

                assert db2.get_project(project.id) is None
                assert db2.get_task(task.id) is None
                assert db2.list_tasks(project.id) == []
                assert db2.list_runs(task.id) == []
                assert db2.list_reviews(task.id) == []
                assert db2.get_project_summary(project.id) == {
                    "project_id": project.id,
                    "total_tasks": 0,
                    "status_counts": {},
                }

                with pytest.raises(OrchestrationNotFoundError, match="Project"):
                    db2.create_task(project.id, title="T2")
                with pytest.raises(OrchestrationNotFoundError, match="Task"):
                    db2.transition_task(task.id, TaskStatus.REVIEW)
                with pytest.raises(OrchestrationNotFoundError, match="Task"):
                    db2.create_run(task.id)
                with pytest.raises(OrchestrationNotFoundError, match="Run"):
                    db2.complete_run(run.id)
                with pytest.raises(OrchestrationNotFoundError, match="Run"):
                    db2.fail_run(run.id)
                with pytest.raises(OrchestrationNotFoundError, match="Task"):
                    db2.submit_review(task.id, approved=True)
            finally:
                db1.close()
                db2.close()


def test_dispatch_lease_expiry_fences_retries_and_attachment(db, monkeypatch):
    """A renewable run ID cannot mutate state after recovery on another connection."""
    now = 100
    monkeypatch.setattr(Orchestration_DB, "_dispatch_now", lambda: now, raising=False)
    project = db.create_project("Project")
    task = db.create_task(project.id, "Dispatch")
    _, old = db.begin_dispatch(task.id)
    db.update_run_session_id(old.id, "original")
    now += Orchestration_DB.DISPATCH_LEASE_SECONDS - 1
    assert db.renew_dispatch(old.id)
    now += 2
    assert db.has_running_run(task.id)
    now += Orchestration_DB.DISPATCH_LEASE_SECONDS
    assert not db.renew_dispatch(old.id)
    with pytest.raises(InvalidTransitionError):
        db.finish_dispatch(old.id, result_summary="late")

    def claim():
        with closing(OrchestrationDB(1, db._db_dir)) as worker:
            try:
                return worker.begin_dispatch(task.id)[1].id
            except InvalidTransitionError:
                return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: claim(), range(2)))
    assert outcomes.count(None) == 1
    with pytest.raises(InvalidTransitionError):
        db.update_run_session_id(old.id, "late")
    with pytest.raises(InvalidTransitionError):
        db.finish_dispatch(old.id, error="stale")
    current, previous = db.list_runs(task.id)
    assert previous.session_id == "original" and previous.status == RunStatus.FAILED
    assert current.status == RunStatus.RUNNING and current.id != old.id


def test_expired_review_does_not_count_as_a_vote(db, monkeypatch):
    """Project reads reconcile abandoned automated reviews, preserving prior completed runs."""
    project = db.create_project("Project")
    task = db.create_task(project.id, "Dispatch", reviewer_agent_type="reviewer")
    _, producer = db.begin_dispatch(task.id)
    db.finish_dispatch(producer.id, result_summary="complete")
    db.begin_review(task.id, review_count=0, agent_type="reviewer")
    monkeypatch.setattr(Orchestration_DB, "_dispatch_now", lambda: 10**11, raising=False)
    with closing(OrchestrationDB(1, db._db_dir)) as worker:
        assert worker.list_tasks(project.id, status=TaskStatus.TRIAGE)[0].id == task.id
        assert worker.get_task(task.id).review_count == 0
        assert not worker.has_running_run(task.id)
        assert worker.list_reviews(task.id) == []
        assert [r.status for r in worker.list_runs(task.id)] == [RunStatus.FAILED, RunStatus.COMPLETED]


def test_automatic_handoff_and_vote_have_no_partial_commits(db):
    """If a handoff or vote fails, the original attempt remains recoverable."""
    project = db.create_project("Project")
    task = db.create_task(project.id, "Dispatch", reviewer_agent_type="reviewer")
    _, producer = db.begin_dispatch(task.id)
    with closing(sqlite3.connect(db._db_path)) as conn:
        conn.execute("CREATE TRIGGER reject_run BEFORE INSERT ON runs BEGIN SELECT RAISE(ABORT, 'no run'); END")
        with pytest.raises(sqlite3.IntegrityError, match="no run"):
            db.advance_dispatch(producer.id, result_summary="done")
        assert db.get_task(task.id).status == TaskStatus.IN_PROGRESS
        assert db.list_runs(task.id)[0].status == RunStatus.RUNNING
        conn.execute("DROP TRIGGER reject_run")
        pending, reviewer = db.advance_dispatch(producer.id, result_summary="done")
        assert pending.status == TaskStatus.REVIEW
        conn.execute("CREATE TRIGGER reject_vote BEFORE INSERT ON reviews BEGIN SELECT RAISE(ABORT, 'no vote'); END")
        with pytest.raises(sqlite3.IntegrityError, match="no vote"):
            db.submit_review(task.id, True, run_id=reviewer.id, expected_review_count=0)
        assert db.get_task(task.id).status == TaskStatus.REVIEW
        assert db.list_runs(task.id)[0].status == RunStatus.RUNNING
        assert db.list_reviews(task.id) == []


def test_unleased_direct_runs_are_not_reclaimed_by_request_recovery(db, monkeypatch):
    project = db.create_project("Project")
    task = db.create_task(project.id, "External run")
    run = db.create_run(task.id)
    monkeypatch.setattr(Orchestration_DB, "_dispatch_now", lambda: 10**11, raising=False)
    assert db.list_runs(task.id)[0].id == run.id
    assert db.has_running_run(task.id)


def test_expired_unbound_run_cannot_be_discarded_by_a_late_setup_failure(db, monkeypatch):
    project = db.create_project("Project")
    task = db.create_task(project.id, "Dispatch")
    _, run = db.begin_dispatch(task.id)
    monkeypatch.setattr(Orchestration_DB, "_dispatch_now", lambda: 10**11)
    with pytest.raises(InvalidTransitionError):
        db.finish_dispatch(run.id, error="late setup failure", discard_unbound=True)
    assert db.get_task(task.id).status == TaskStatus.TRIAGE
    assert db.list_runs(task.id)[0].error == "dispatch_lease_expired"


def test_v5_upgrade_grants_a_single_grace_period_to_unowned_dispatches(tmp_path, monkeypatch):
    """Reopening an upgraded file cannot keep a pre-upgrade attempt alive forever."""
    with closing(OrchestrationDB(1, tmp_path)) as legacy:
        project = legacy.create_project("Project")
        task = legacy.create_task(project.id, "Old request")
        legacy.transition_task(task.id, TaskStatus.IN_PROGRESS)
        legacy.create_run(task.id, session_id="old-session")
    with closing(sqlite3.connect(tmp_path / "orchestration.db")) as conn:
        conn.executescript("""
            DROP INDEX idx_dispatch_expiry;
            ALTER TABLE runs DROP COLUMN dispatch_expires_at;
            PRAGMA user_version = 5;
        """)

    now = 100
    monkeypatch.setattr(Orchestration_DB, "_dispatch_now", lambda: now)
    with closing(OrchestrationDB(1, tmp_path)) as upgraded:
        assert upgraded.has_running_run(task.id)
    now += Orchestration_DB.DISPATCH_LEASE_SECONDS
    with closing(OrchestrationDB(2, tmp_path)) as other:
        assert other.get_task(task.id) is None
    with closing(OrchestrationDB(1, tmp_path)) as reopened:
        assert reopened.get_task(task.id).status == TaskStatus.TRIAGE
        assert reopened.list_runs(task.id)[0].session_id == "old-session"


def test_project_recovery_commits_bounded_pages(db, monkeypatch):
    """An interrupted second page cannot roll back the first page or strand its own claim."""
    project = db.create_project("Project")
    for i in range(65):
        task = db.create_task(project.id, f"Dispatch {i}")
        _, last = db.begin_dispatch(task.id)
    monkeypatch.setattr(Orchestration_DB, "_dispatch_now", lambda: 10**11)
    with closing(sqlite3.connect(db._db_path)) as conn:
        conn.execute("""
            CREATE TRIGGER interrupt_last BEFORE UPDATE OF status ON runs
            WHEN OLD.id = (SELECT MAX(id) FROM runs)
            BEGIN SELECT RAISE(ABORT, 'interrupted'); END
        """)
        with pytest.raises(sqlite3.IntegrityError, match="interrupted"):
            db.list_tasks(project.id)
        assert conn.execute("SELECT COUNT(*) FROM tasks WHERE status = 'triage'").fetchone()[0] == 64
        assert conn.execute("SELECT id FROM runs WHERE status = 'running'").fetchall() == [(last.id,)]
        conn.execute("DROP TRIGGER interrupt_last")
    assert len(db.list_tasks(project.id, TaskStatus.TRIAGE)) == 65


def test_refusal_releases_only_the_current_owned_unbound_claim(db):
    project = db.create_project("Project")
    original = db.create_task(project.id, "Task")
    task, claim = db.begin_dispatch(original.id)
    with closing(OrchestrationDB(2, db._db_dir)) as stranger:
        stranger.release_dispatch_claim(claim.id, original)
    assert db.has_running_run(task.id)

    db.release_dispatch_claim(claim.id, original)
    assert db.get_task(task.id).status == original.status
    assert not db.list_runs(task.id)
    _, retry = db.begin_dispatch(original.id)
    db.release_dispatch_claim(claim.id, original)
    db.update_run_session_id(retry.id, "admitted")
    db.release_dispatch_claim(retry.id, original)
    assert db.has_running_run(task.id)
    assert db.get_task(task.id).status == TaskStatus.IN_PROGRESS


def test_dispatch_refusal_preserves_revision_and_nonmatching_task_state(db):
    task = db.create_task(db.create_project("Project").id, "Task", reviewer_agent_type="reviewer")
    _, producer = db.begin_dispatch(task.id)
    db.finish_dispatch(producer.id, result_summary="First revision")
    with pytest.raises(InvalidTransitionError, match="changed during dispatch preflight"):
        db.begin_dispatch(task.id, expected_task=task)
    revision = db.submit_review(task.id, False, feedback="Revise")
    _, claim = db.begin_dispatch(task.id, expected_task=revision)
    db.release_dispatch_claim(claim.id, revision)
    assert [run.id for run in db.list_runs(task.id)] == [producer.id]
    assert db.get_task(task.id).status == TaskStatus.IN_PROGRESS
    _, retry = db.begin_dispatch(task.id)
    db.transition_task(task.id, TaskStatus.TRIAGE)
    db.release_dispatch_claim(retry.id, revision)
    assert db.get_task(task.id).status == TaskStatus.TRIAGE
    assert not db.has_running_run(task.id)


def test_release_dispatch_claim_ignores_expired_lease(db, monkeypatch):
    """An expired admission claim must not rewind a task after its lease lapses."""
    from tldw_Server_API.app.core.DB_Management import Orchestration_DB as orch_mod

    now = 100
    monkeypatch.setattr(orch_mod, "_dispatch_now", lambda: now)
    original = db.create_task(db.create_project("Project").id, "Task")
    _, claim = db.begin_dispatch(original.id)
    now += orch_mod.DISPATCH_LEASE_SECONDS + 1
    db.release_dispatch_claim(claim.id, original)
    # The expired row was not deleted/rewound to READY; recovery marks it expired and triages the task.
    assert db.get_task(original.id).status == TaskStatus.TRIAGE
    runs = db.list_runs(original.id)
    assert len(runs) == 1 and runs[0].id == claim.id and runs[0].error == "dispatch_lease_expired"
