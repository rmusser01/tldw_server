"""Orchestration model, persistence and compatibility contracts."""

from __future__ import annotations

from contextlib import closing

import pytest

from tldw_Server_API.app.core.Agent_Orchestration import db_factory
from tldw_Server_API.app.core.Agent_Orchestration.models import (
    RunStatus,
    TaskStatus,
    is_valid_transition,
)
from tldw_Server_API.app.core.Agent_Orchestration.orchestration_service import (
    get_orchestration_db,
)
from tldw_Server_API.app.core.DB_Management.Orchestration_DB import OrchestrationDB

pytestmark = pytest.mark.unit


@pytest.fixture
def db(tmp_path):
    with closing(OrchestrationDB(1, tmp_path)) as store:
        yield store


# ---- State machine tests ----


def test_valid_transitions():
    assert is_valid_transition(TaskStatus.TODO, TaskStatus.IN_PROGRESS)
    assert is_valid_transition(TaskStatus.IN_PROGRESS, TaskStatus.REVIEW)
    assert is_valid_transition(TaskStatus.IN_PROGRESS, TaskStatus.TRIAGE)
    assert is_valid_transition(TaskStatus.REVIEW, TaskStatus.COMPLETE)
    assert is_valid_transition(TaskStatus.REVIEW, TaskStatus.TRIAGE)
    assert is_valid_transition(TaskStatus.REVIEW, TaskStatus.IN_PROGRESS)
    assert is_valid_transition(TaskStatus.TRIAGE, TaskStatus.TODO)
    assert is_valid_transition(TaskStatus.TRIAGE, TaskStatus.IN_PROGRESS)


def test_invalid_transitions():
    assert not is_valid_transition(TaskStatus.TODO, TaskStatus.COMPLETE)
    assert not is_valid_transition(TaskStatus.TODO, TaskStatus.REVIEW)
    assert not is_valid_transition(TaskStatus.COMPLETE, TaskStatus.TODO)
    assert not is_valid_transition(TaskStatus.COMPLETE, TaskStatus.IN_PROGRESS)
    assert not is_valid_transition(TaskStatus.IN_PROGRESS, TaskStatus.TODO)


# ---- Project CRUD tests ----


def test_create_project(db):
    project = db.create_project(name="Test Project")
    assert project.id == 1
    assert project.name == "Test Project"
    assert project.user_id == 1


def test_list_projects_filters_by_user(db, tmp_path):
    db.create_project(name="P1")
    with closing(OrchestrationDB(2, tmp_path)) as other:
        other.create_project(name="P2")

    projects = db.list_projects()
    assert len(projects) == 1
    assert projects[0].name == "P1"


def test_delete_project_cascades(db):
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1")
    run = db.create_run(task.id)
    db.complete_run(run.id)

    assert db.delete_project(project.id) is True
    assert db.get_project(project.id) is None
    assert db.get_task(task.id) is None


# ---- Task CRUD tests ----


def test_create_task(db):
    project = db.create_project(name="P1")
    task = db.create_task(
        project.id,
        title="Task 1",
        description="Do something",
        agent_type="claude_code",
    )
    assert task.id == 1
    assert task.title == "Task 1"
    assert task.status == TaskStatus.TODO
    assert task.agent_type == "claude_code"


def test_create_task_nonexistent_project(db):
    with pytest.raises(ValueError, match="Project 999 not found"):
        db.create_task(999, title="T1")


def test_list_tasks_with_status_filter(db):
    project = db.create_project(name="P1")
    db.create_task(project.id, title="T1")
    t2 = db.create_task(project.id, title="T2")
    db.transition_task(t2.id, TaskStatus.IN_PROGRESS)

    todo_tasks = db.list_tasks(project.id, status=TaskStatus.TODO)
    assert len(todo_tasks) == 1

    ip_tasks = db.list_tasks(project.id, status=TaskStatus.IN_PROGRESS)
    assert len(ip_tasks) == 1


# ---- Dependency tests ----


def test_dependency_gating(db):
    project = db.create_project(name="P1")
    t1 = db.create_task(project.id, title="T1")
    t2 = db.create_task(project.id, title="T2", dependency_id=t1.id)

    # T2 depends on T1, which is TODO → not ready
    assert db.check_dependency_ready(t2.id) is False

    # Complete T1
    db.transition_task(t1.id, TaskStatus.IN_PROGRESS)
    db.transition_task(t1.id, TaskStatus.REVIEW)
    db.transition_task(t1.id, TaskStatus.COMPLETE)

    # Now T2 should be ready
    assert db.check_dependency_ready(t2.id) is True


def test_cycle_detection(db):
    project = db.create_project(name="P1")
    t1 = db.create_task(project.id, title="T1")
    t2 = db.create_task(project.id, title="T2", dependency_id=t1.id)

    # T3 depending on T2 depending on T1 → no cycle
    t3 = db.create_task(project.id, title="T3", dependency_id=t2.id)
    assert t3.dependency_id == t2.id


def test_no_dependency_always_ready(db):
    project = db.create_project(name="P1")
    t1 = db.create_task(project.id, title="T1")

    assert db.check_dependency_ready(t1.id) is True


# ---- State transition tests ----


def test_transition_todo_to_inprogress(db):
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1")

    updated = db.transition_task(task.id, TaskStatus.IN_PROGRESS)
    assert updated.status == TaskStatus.IN_PROGRESS


def test_invalid_transition_raises(db):
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1")

    with pytest.raises(ValueError, match="Invalid transition"):
        db.transition_task(task.id, TaskStatus.COMPLETE)


# ---- Run tests ----


def test_create_and_complete_run(db):
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1", agent_type="claude_code")

    run = db.create_run(task.id, session_id="acp-session-1")
    assert run.status == RunStatus.RUNNING
    assert run.session_id == "acp-session-1"
    assert run.agent_type == "claude_code"

    completed = db.complete_run(run.id, result_summary="Done")
    assert completed.status == RunStatus.COMPLETED
    assert completed.result_summary == "Done"


def test_fail_run(db):
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1")

    run = db.create_run(task.id)
    failed = db.fail_run(run.id, error="Timeout")
    assert failed.status == RunStatus.FAILED
    assert failed.error == "Timeout"


def test_legacy_sqlite_factory_reexports_dedicated_factory():
    """Legacy service imports should continue to expose the durable DB factory."""
    assert get_orchestration_db is db_factory.get_orchestration_db


def test_sqlite_factory_is_available_from_dedicated_module(monkeypatch, tmp_path):
    """The dedicated factory should construct per-user OrchestrationDB instances."""
    sentinel = object()

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path / "user_dbs"))
    db_factory.get_orchestration_db.cache_clear()
    monkeypatch.setattr(
        db_factory.OrchestrationDB,
        "for_user",
        classmethod(lambda cls, user_id: sentinel),
        raising=False,
    )

    try:
        assert db_factory.get_orchestration_db(7) is sentinel
    finally:
        db_factory.get_orchestration_db.cache_clear()


def test_list_runs(db):
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1")

    first = db.create_run(task.id, session_id="s1")
    db.complete_run(first.id)
    db.create_run(task.id, session_id="s2")

    runs = db.list_runs(task.id)
    assert len(runs) == 2


# ---- Reviewer gate tests ----


def test_review_approved(db):
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1")
    db.transition_task(task.id, TaskStatus.IN_PROGRESS)
    db.transition_task(task.id, TaskStatus.REVIEW)

    result = db.submit_review(task.id, approved=True)
    assert result.status == TaskStatus.COMPLETE
    assert result.review_count == 1


def test_review_rejected_returns_to_inprogress(db):
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1", max_review_attempts=3)
    db.transition_task(task.id, TaskStatus.IN_PROGRESS)
    db.transition_task(task.id, TaskStatus.REVIEW)

    result = db.submit_review(task.id, approved=False)
    assert result.status == TaskStatus.IN_PROGRESS
    assert result.review_count == 1


def test_review_max_attempts_triggers_triage(db):
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1", max_review_attempts=2)

    # First review cycle
    db.transition_task(task.id, TaskStatus.IN_PROGRESS)
    db.transition_task(task.id, TaskStatus.REVIEW)
    db.submit_review(task.id, approved=False)  # review_count=1, back to inprogress

    # Second review cycle
    db.transition_task(task.id, TaskStatus.REVIEW)
    result = db.submit_review(task.id, approved=False)  # review_count=2 >= max(2) → triage
    assert result.status == TaskStatus.TRIAGE
    assert result.review_count == 2


def test_review_on_non_review_task_raises(db):
    project = db.create_project(name="P1")
    task = db.create_task(project.id, title="T1")

    with pytest.raises(ValueError, match="not in review status"):
        db.submit_review(task.id, approved=True)


# ---- Summary test ----


def test_project_summary(db):
    project = db.create_project(name="P1")
    db.create_task(project.id, title="T1")
    t2 = db.create_task(project.id, title="T2")
    db.transition_task(t2.id, TaskStatus.IN_PROGRESS)

    summary = db.get_project_summary(project.id)
    assert summary["total_tasks"] == 2
    assert summary["status_counts"]["todo"] == 1
    assert summary["status_counts"]["inprogress"] == 1
