from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.config import settings
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseConfig
from tldw_Server_API.app.core.DB_Management.backends.factory import DatabaseBackendFactory
from tldw_Server_API.app.core.DB_Management.Collections_DB import CollectionsDatabase
from tldw_Server_API.app.core.DB_Management.db_path_utils import DatabasePaths
from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB
from tldw_Server_API.app.core.Personalization.companion_lifecycle import (
    purge_companion_scope,
    rebuild_companion_scope,
)
from tldw_Server_API.app.core.Personalization.companion_reflection_jobs import run_companion_reflection_job

pytestmark = pytest.mark.unit


@pytest.fixture()
def companion_lifecycle_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> Iterator[SimpleNamespace]:
    base_dir = tmp_path / "test_companion_lifecycle"
    base_dir.mkdir(parents=True, exist_ok=True)
    prev_base_dir = settings.get("USER_DB_BASE_DIR")
    settings.USER_DB_BASE_DIR = str(base_dir)
    monkeypatch.setenv("USER_DB_BASE_DIR", str(base_dir))

    user_id = "1"
    personalization_db = PersonalizationDB(str(DatabasePaths.get_personalization_db_path(user_id)))
    collections_db = CollectionsDatabase.for_user(user_id=int(user_id))
    personalization_db.update_profile(user_id, enabled=1)

    try:
        yield SimpleNamespace(
            user_id=user_id,
            personalization_db=personalization_db,
            collections_db=collections_db,
        )
    finally:
        if prev_base_dir is not None:
            settings.USER_DB_BASE_DIR = prev_base_dir
        else:
            try:
                del settings.USER_DB_BASE_DIR
            except AttributeError:
                pass


def _seed_explicit_activity(env: SimpleNamespace) -> None:
    env.personalization_db.insert_companion_activity_event(
        user_id=env.user_id,
        event_type="reading_item_saved",
        source_type="reading_item",
        source_id="101",
        surface="api.reading",
        dedupe_key="reading_item_saved:101",
        tags=["project-alpha", "backlog"],
        provenance={"capture_mode": "explicit"},
        metadata={"title": "Alpha kickoff"},
    )
    env.personalization_db.insert_companion_activity_event(
        user_id=env.user_id,
        event_type="note_updated",
        source_type="note",
        source_id="202",
        surface="api.notes",
        dedupe_key="note_updated:202",
        tags=["project-alpha", "backlog"],
        provenance={"capture_mode": "explicit"},
        metadata={"title": "Backlog review notes"},
    )


def _seed_reflection(env: SimpleNamespace) -> str:
    _seed_explicit_activity(env)
    env.personalization_db.upsert_companion_knowledge_card(
        user_id=env.user_id,
        card_type="project_focus",
        title="Current focus",
        summary="Recent explicit activity clusters around 'project-alpha'.",
        evidence=[{"source_id": "101"}, {"source_id": "202"}],
        score=0.9,
    )
    result = run_companion_reflection_job(
        user_id=env.user_id,
        cadence="daily",
        scheduled_for="2026-03-10T15:00:00Z",
        personalization_db=env.personalization_db,
        collections_db=env.collections_db,
    )
    assert result["status"] == "completed"
    return str(result["reflection_id"])


def _seed_manual_goal(env: SimpleNamespace) -> str:
    return env.personalization_db.create_companion_goal(
        user_id=env.user_id,
        title="Follow up on backlog",
        description=None,
        goal_type="manual",
        config={},
        progress={"completed_count": 0},
        origin_kind="manual",
        progress_mode="manual",
        evidence=[],
        status="active",
    )


def test_purge_reflections_removes_activity_and_linked_notifications(
    companion_lifecycle_env: SimpleNamespace,
) -> None:
    reflection_id = _seed_reflection(companion_lifecycle_env)

    result = purge_companion_scope(
        user_id=companion_lifecycle_env.user_id,
        scope="reflections",
        personalization_db=companion_lifecycle_env.personalization_db,
        collections_db=companion_lifecycle_env.collections_db,
    )

    assert result["status"] == "completed"
    assert result["deleted_counts"]["reflections"] == 1
    assert result["deleted_counts"]["notifications"] == 1

    rows, _ = companion_lifecycle_env.personalization_db.list_companion_activity_events(
        companion_lifecycle_env.user_id,
        limit=50,
        offset=0,
    )
    assert all(row["id"] != reflection_id for row in rows)
    assert companion_lifecycle_env.collections_db.list_user_notifications(limit=10, offset=0) == []


def test_rebuild_knowledge_recomputes_cards_without_touching_manual_goals(
    companion_lifecycle_env: SimpleNamespace,
) -> None:
    manual_goal_id = _seed_manual_goal(companion_lifecycle_env)
    _seed_explicit_activity(companion_lifecycle_env)

    result = rebuild_companion_scope(
        user_id=companion_lifecycle_env.user_id,
        scope="knowledge",
        personalization_db=companion_lifecycle_env.personalization_db,
    )

    assert result["status"] == "completed"
    assert result["rebuilt_counts"]["knowledge"] >= 1
    goals = companion_lifecycle_env.personalization_db.list_companion_goals(companion_lifecycle_env.user_id)
    assert any(goal["id"] == manual_goal_id and goal["origin_kind"] == "manual" for goal in goals)

    cards = companion_lifecycle_env.personalization_db.list_companion_knowledge_cards(
        companion_lifecycle_env.user_id,
        status="active",
    )
    assert cards


def test_rebuild_goal_progress_is_non_destructive_without_derivation_logic(
    companion_lifecycle_env: SimpleNamespace,
) -> None:
    goal_id = companion_lifecycle_env.personalization_db.create_companion_goal(
        user_id=companion_lifecycle_env.user_id,
        title="Computed backlog progress",
        description=None,
        goal_type="manual",
        config={},
        progress={"completed_count": 2},
        origin_kind="manual",
        progress_mode="computed",
        evidence=[],
        status="active",
    )

    result = rebuild_companion_scope(
        user_id=companion_lifecycle_env.user_id,
        scope="goal_progress",
        personalization_db=companion_lifecycle_env.personalization_db,
    )

    assert result["status"] == "completed"
    assert result["deleted_counts"]["goal_progress"] == 0
    goal = next(
        goal
        for goal in companion_lifecycle_env.personalization_db.list_companion_goals(
            companion_lifecycle_env.user_id
        )
        if goal["id"] == goal_id
    )
    assert goal["progress"] == {"completed_count": 2}


def test_rebuild_derived_goals_is_non_destructive_without_derivation_logic(
    companion_lifecycle_env: SimpleNamespace,
) -> None:
    goal_id = companion_lifecycle_env.personalization_db.create_companion_goal(
        user_id=companion_lifecycle_env.user_id,
        title="Derived focus goal",
        description=None,
        goal_type="derived_focus",
        config={},
        progress={},
        origin_kind="derived",
        progress_mode="computed",
        evidence=[],
        status="active",
    )

    result = rebuild_companion_scope(
        user_id=companion_lifecycle_env.user_id,
        scope="derived_goals",
        personalization_db=companion_lifecycle_env.personalization_db,
    )

    assert result["status"] == "completed"
    assert result["deleted_counts"]["derived_goals"] == 0
    goals = companion_lifecycle_env.personalization_db.list_companion_goals(
        companion_lifecycle_env.user_id
    )
    assert any(goal["id"] == goal_id for goal in goals)


@pytest.mark.parametrize("operation", [purge_companion_scope, rebuild_companion_scope])
@pytest.mark.parametrize("after_commit", [False, True])
def test_retry_reflection_cleanup_preserves_links_until_notifications_commit(
    companion_lifecycle_env: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    operation: Callable[..., dict[str, Any]],
    after_commit: bool,
) -> None:
    env = companion_lifecycle_env
    original_id = _seed_reflection(env)
    db, cdb = env.personalization_db, env.collections_db
    delete = cdb.delete_user_notifications_by_link

    def interrupted(**kwargs: Any) -> None:
        if after_commit:
            delete(**kwargs)
        raise RuntimeError("notification cleanup interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(cdb, "delete_user_notifications_by_link", interrupted)
        with pytest.raises(RuntimeError, match="notification cleanup interrupted"):
            operation(user_id="1", scope="reflections", personalization_db=db, collections_db=cdb)

    assert db.get_companion_activity_event("1", original_id) is not None  # nosec B101
    assert cdb.count_user_notifications() == int(not after_commit)  # nosec B101
    result = operation(user_id="1", scope="reflections", personalization_db=db, collections_db=cdb)
    assert result["deleted_counts"]["reflections"] == 1  # nosec B101
    assert result["deleted_counts"]["notifications"] == int(not after_commit)  # nosec B101
    assert db.get_companion_activity_event("1", original_id) is None  # nosec B101
    notifications = cdb.list_user_notifications()
    assert all(row.link_id != original_id for row in notifications)  # nosec B101
    if operation is rebuild_companion_scope:
        assert result["rebuilt_counts"]["reflections"] == 2  # nosec B101
        assert len(notifications) == 2  # nosec B101
        assert all(db.get_companion_activity_event("1", row.link_id) for row in notifications)  # nosec B101
    else:
        assert notifications == []  # nosec B101


def test_reflection_purge_preserves_new_slot_and_other_owners(
    companion_lifecycle_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = companion_lifecycle_env
    db, cdb = env.personalization_db, env.collections_db
    target = _seed_reflection(env)
    other = CollectionsDatabase.from_backend("2", cdb.backend)
    unrelated = {"kind": "reminder", "title": "Keep", "message": "Original", "severity": "info", "link_id": target}
    other.create_user_notification(**unrelated, link_type="companion_reflection")
    cdb.create_user_notification(**unrelated, link_type="reminder")
    other_event = db.insert_companion_activity_event(
        user_id="2",
        event_type="companion_reflection_generated",
        source_type="companion_reflection",
        source_id="older",
        surface="jobs.companion",
        dedupe_key="other-slot",
    )
    capture = db.list_companion_reflection_activity_ids
    newer: dict[str, Any] = {}

    def insert_after_capture(user_id: str) -> list[str]:
        snapshot = capture(user_id)
        assert snapshot == [target]  # nosec B101
        newer.update(run_companion_reflection_job(user_id="1", cadence="weekly"))
        return snapshot

    monkeypatch.setattr(db, "list_companion_reflection_activity_ids", insert_after_capture)
    result = purge_companion_scope(user_id="1", scope="reflections", personalization_db=db, collections_db=cdb)
    assert result["deleted_counts"]["reflections"] == result["deleted_counts"]["notifications"] == 1  # nosec B101
    assert db.get_companion_activity_event("1", target) is None  # nosec B101
    assert db.get_companion_activity_event("1", newer["reflection_id"]) is not None  # nosec B101
    assert db.get_companion_activity_event("2", other_event) is not None  # nosec B101
    assert {row.link_id for row in cdb.list_user_notifications()} == {target, newer["reflection_id"]}  # nosec B101
    assert {row.link_id for row in other.list_user_notifications()} == {target}  # nosec B101


def test_delivery_cannot_recreate_link_after_purge(
    companion_lifecycle_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = companion_lifecycle_env
    db, cdb = env.personalization_db, env.collections_db
    _seed_explicit_activity(env)
    insert = db.insert_companion_activity_event

    def purge_after_insert(**kwargs: Any) -> str:
        reflection_id = insert(**kwargs)
        result = purge_companion_scope(user_id="1", scope="reflections")
        assert result["deleted_counts"]["reflections"] == 1  # nosec B101
        return reflection_id

    monkeypatch.setattr(db, "insert_companion_activity_event", purge_after_insert)
    result = run_companion_reflection_job(user_id="1", cadence="daily", personalization_db=db, collections_db=cdb)
    assert result["status"] == "skipped"  # nosec B101
    assert cdb.list_user_notifications() == []  # nosec B101


@pytest.mark.integration
def test_source_rollback_after_postgres_notification_delete_is_retryable(
    companion_lifecycle_env: SimpleNamespace,
    pg_database_config: DatabaseConfig,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env = companion_lifecycle_env
    db = env.personalization_db
    backend = DatabaseBackendFactory.create_backend(pg_database_config)
    try:
        cdb = CollectionsDatabase.from_backend(env.user_id, backend)
        env.collections_db = cdb
        target = _seed_reflection(env)
        delete = db.delete_companion_reflection_activity_events

        def fail_before_commit(*args: Any) -> None:
            deleted = delete(*args)
            assert deleted == 1  # nosec B101
            raise RuntimeError("source commit interrupted")

        with monkeypatch.context() as patch:
            patch.setattr(db, "delete_companion_reflection_activity_events", fail_before_commit)
            with pytest.raises(RuntimeError, match="source commit interrupted"):
                purge_companion_scope(user_id="1", scope="reflections", personalization_db=db, collections_db=cdb)
        assert db.get_companion_activity_event("1", target) is not None  # nosec B101
        assert cdb.count_user_notifications() == 0  # nosec B101
        result = purge_companion_scope(user_id="1", scope="reflections", personalization_db=db, collections_db=cdb)
        assert result["deleted_counts"]["reflections"] == 1  # nosec B101
        assert result["deleted_counts"]["notifications"] == 0  # nosec B101
        assert db.get_companion_activity_event("1", target) is None  # nosec B101
    finally:
        CollectionsDatabase._bootstrapped_backend_targets.discard(CollectionsDatabase._backend_target_key(backend))
        backend.get_pool().close_all()


def test_same_slot_retry_during_purge_cannot_recreate_notification(
    companion_lifecycle_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = companion_lifecycle_env
    target = _seed_reflection(env)
    cdb = env.collections_db
    peer = PersonalizationDB.for_user("1")
    lookup = peer.get_companion_activity_event_id_by_dedupe_key
    delete = cdb.delete_user_notifications_by_link
    notification_deleted = Event()
    retry_found_slot = Event()

    def intercept_lookup(**kwargs: str) -> str:
        found = lookup(**kwargs)
        assert found == target  # nosec B101
        retry_found_slot.set()
        return found

    def pause_after_delete(**kwargs: Any) -> int:
        count = delete(**kwargs)
        notification_deleted.set()
        assert retry_found_slot.wait(5)  # nosec B101
        return count

    monkeypatch.setattr(peer, "get_companion_activity_event_id_by_dedupe_key", intercept_lookup)
    monkeypatch.setattr(cdb, "delete_user_notifications_by_link", pause_after_delete)
    with ThreadPoolExecutor(max_workers=1) as executor:
        purge = executor.submit(
            purge_companion_scope,
            user_id="1",
            scope="reflections",
            personalization_db=env.personalization_db,
            collections_db=cdb,
        )
        assert notification_deleted.wait(5)  # nosec B101
        retry = run_companion_reflection_job(
            user_id="1", cadence="daily", scheduled_for="2026-03-10T15:00:00Z", personalization_db=peer
        )
        assert purge.result(timeout=5)["deleted_counts"]["reflections"] == 1  # nosec B101
    assert retry["status"] == "skipped"  # nosec B101
    assert cdb.list_user_notifications() == []  # nosec B101


def test_purge_of_multiple_batches_counts_only_remaining_work_on_retry(
    companion_lifecycle_env: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = companion_lifecycle_env
    db, cdb = env.personalization_db, env.collections_db
    events = [
        {
            "event_type": "companion_reflection_generated",
            "source_type": "companion_reflection",
            "source_id": str(index),
            "surface": "jobs.companion",
            "dedupe_key": f"historical:{index}",
        }
        for index in range(251)
    ]
    db.insert_companion_activity_events_bulk(user_id="1", events=events)
    delete = cdb.delete_user_notifications_by_link
    batches: list[int] = []

    def interrupt_second_batch(*, link_ids: list[str], link_type: str) -> int:
        batches.append(len(link_ids))
        if len(batches) == 2:
            raise RuntimeError("second batch interrupted")
        return delete(link_ids=link_ids, link_type=link_type)

    with monkeypatch.context() as patch:
        patch.setattr(cdb, "delete_user_notifications_by_link", interrupt_second_batch)
        with pytest.raises(RuntimeError, match="second batch interrupted"):
            purge_companion_scope(user_id="1", scope="reflections", personalization_db=db, collections_db=cdb)
    remaining = len(db.list_companion_reflection_activity_ids("1"))
    assert remaining == len(events) - batches[0] > 0  # nosec B101
    result = purge_companion_scope(user_id="1", scope="reflections", personalization_db=db, collections_db=cdb)
    assert result["deleted_counts"]["reflections"] == remaining  # nosec B101
    assert db.list_companion_reflection_activity_ids("1") == []  # nosec B101
