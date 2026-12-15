"""Per-owner replacement through both scheduled and explicit Companion refresh paths."""

import asyncio
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from tldw_Server_API.app.core.DB_Management.Personalization_DB import PersonalizationDB, UsageEvent
from tldw_Server_API.app.core.Personalization.companion_lifecycle import rebuild_companion_scope
from tldw_Server_API.app.services.personalization_consolidation import PersonalizationConsolidationService


@pytest.fixture
def owner_store(tmp_path, monkeypatch):
    db = PersonalizationDB.for_path(tmp_path / "personalization.db")
    for source_id in ("1", "2"):
        db.insert_companion_activity_event(
            user_id="alice",
            event_type="reading.saved",
            source_type="reading_item",
            source_id=source_id,
            surface="reading",
            dedupe_key=source_id,
            tags=["research"],
            provenance={"capture_mode": "explicit"},
            metadata={"title": source_id},
        )
    db.upsert_companion_knowledge_card(
        user_id="alice", card_type="project_focus", title="Current focus", summary="before"
    )
    db.upsert_companion_knowledge_card(
        user_id="alice", card_type="topic_focus", title="Emerging topic", summary="obsolete"
    )
    db.upsert_companion_knowledge_card(
        user_id="bob", card_type="project_focus", title="Current focus", summary="other owner"
    )
    service = PersonalizationConsolidationService()
    monkeypatch.setattr(service, "_get_user_db", lambda *args, **kwargs: db)
    return db, service


def refresh(db, service, path):
    if path == "scheduled":
        return asyncio.run(service.trigger_consolidation("alice"))
    return rebuild_companion_scope(user_id="alice", scope="knowledge", personalization_db=db)


@pytest.mark.parametrize("path", ["scheduled", "explicit"])
def test_readers_observe_complete_replacements_and_matching_cards_keep_ids(owner_store, monkeypatch, path):
    db, service = owner_store
    reader = PersonalizationDB.for_path(db.db_path)
    before = reader.list_companion_knowledge_cards("alice")
    old_id = next(c["id"] for c in before if c["card_type"] == "project_focus")
    other = reader.list_companion_knowledge_cards("bob")
    writing, finish = Event(), Event()

    def pause_writer():
        writing.set()
        if not finish.wait(5):
            raise RuntimeError("test writer did not resume")
        return 0

    connect = db._connect

    def instrumented_connect():
        connection = connect()
        connection.create_function("pause_card_writer", 0, pause_writer)
        return connection

    monkeypatch.setattr(db, "_connect", instrumented_connect)
    with db.transaction() as conn:
        conn.execute("""
            CREATE TRIGGER pause_card AFTER INSERT ON companion_knowledge_cards
            WHEN NEW.card_type = 'source_focus' BEGIN SELECT pause_card_writer(); END
        """)
    with ThreadPoolExecutor(max_workers=1) as executor:
        running = executor.submit(refresh, db, service, path)
        try:
            assert writing.wait(4)  # nosec B101
            assert reader.list_companion_knowledge_cards("alice") == before  # nosec B101
        finally:
            finish.set()
        result = running.result(timeout=5)
    if path == "explicit":
        assert result["deleted_counts"]["knowledge"] == 1  # nosec B101
        assert result["rebuilt_counts"]["knowledge"] == 2  # nosec B101
    else:
        assert result is True  # nosec B101
    after = {c["card_type"]: c for c in reader.list_companion_knowledge_cards("alice")}
    assert set(after) == {"project_focus", "source_focus"}  # nosec B101
    assert after["project_focus"]["id"] == old_id  # nosec B101
    assert after["project_focus"]["summary"] != "before"  # nosec B101
    refresh(db, service, path)
    assert {c["card_type"]: c for c in reader.list_companion_knowledge_cards("alice")} == after  # nosec B101
    assert reader.list_companion_knowledge_cards("bob") == other  # nosec B101


@pytest.mark.parametrize("path", ["scheduled", "explicit"])
def test_interrupted_card_publication_preserves_snapshot_and_status_until_retry(owner_store, path):
    db, service = owner_store
    reader = PersonalizationDB.for_path(db.db_path)
    before = reader.list_companion_knowledge_cards("alice")
    db.insert_usage_event(UsageEvent(user_id="alice", type="test", tags=["score"]))
    service._last_tick["alice"] = "previous successful refresh"
    with db.transaction() as conn:
        conn.execute("""
            CREATE TRIGGER reject_card BEFORE INSERT ON companion_knowledge_cards
            WHEN NEW.card_type = 'source_focus' BEGIN SELECT RAISE(ABORT, 'test interrupted refresh'); END
        """)
    if path == "scheduled":
        assert refresh(db, service, path) is False  # nosec B101
    else:
        with pytest.raises(sqlite3.IntegrityError, match="interrupted refresh"):
            refresh(db, service, path)
    assert reader.list_companion_knowledge_cards("alice") == before  # nosec B101
    assert service.get_status()["last_ticks"]["alice"] == "previous successful refresh"  # nosec B101
    assert db.topic_counts("alice") == 0  # nosec B101
    with db.transaction() as conn:
        conn.execute("DROP TRIGGER reject_card")
    result = refresh(db, service, path)
    if path == "scheduled":
        assert result is True  # nosec B101
        assert service.get_status()["last_ticks"]["alice"] != "previous successful refresh"  # nosec B101
    else:
        assert result["status"] == "completed"  # nosec B101
    assert {c["card_type"] for c in reader.list_companion_knowledge_cards("alice")} == {"source_focus", "project_focus"}  # nosec B101


def test_empty_refresh_removes_only_the_requested_owners_derived_cards(owner_store):
    db, _ = owner_store
    before = db.list_companion_knowledge_cards("alice")
    result = rebuild_companion_scope(user_id="bob", scope="knowledge", personalization_db=db)
    assert result["deleted_counts"]["knowledge"] == 1  # nosec B101
    assert result["rebuilt_counts"]["knowledge"] == 0  # nosec B101
    assert db.list_companion_knowledge_cards("alice") == before  # nosec B101
    assert db.list_companion_knowledge_cards("bob") == []  # nosec B101


@pytest.mark.asyncio
async def test_invalid_owner_inputs_leave_last_success_and_other_periodic_targets_intact(owner_store, monkeypatch):
    from tldw_Server_API.app.services.personalization_consolidation import ConsolidationTarget

    db, service = owner_store
    db.update_profile("alice", enabled=1)
    db.update_profile("bob", enabled=1)
    db.create_companion_goal(user_id="bob", title="Bob goal", description=None, goal_type="manual")
    previous = db.list_companion_knowledge_cards("alice")
    with db.transaction() as conn:
        conn.execute("UPDATE companion_activity_events SET tags = '{broken' WHERE user_id = 'alice'")
    monkeypatch.setattr(
        service,
        "_enumerate_user_targets",
        lambda: [
            ConsolidationTarget("alice", "shared"),
            ConsolidationTarget("bob", "shared"),
        ],
    )
    service.config.interval_seconds = 0.03
    assert await service.trigger_consolidation("alice") is False  # nosec B101
    await service.start()
    try:
        async with asyncio.timeout(3):
            while "bob" not in service.get_status()["last_ticks"]:
                await asyncio.sleep(0.01)
        assert "alice" not in service.get_status()["last_ticks"]  # nosec B101
        assert db.list_companion_knowledge_cards("alice") == previous  # nosec B101
        with db.transaction() as conn:
            conn.execute("""UPDATE companion_activity_events SET tags = '["research"]' WHERE user_id = 'alice'""")
        async with asyncio.timeout(3):
            while "alice" not in service.get_status()["last_ticks"]:
                await asyncio.sleep(0.01)
    finally:
        await service.stop()
    assert {c["card_type"] for c in db.list_companion_knowledge_cards("alice")} == {"source_focus", "project_focus"}  # nosec B101


@pytest.mark.asyncio
async def test_periodic_refresh_preserves_opted_out_profile_and_existing_cards(owner_store, monkeypatch):
    from tldw_Server_API.app.services.personalization_consolidation import ConsolidationTarget

    db, service = owner_store
    db.update_profile("alice", enabled=0)
    db.update_profile("bob", enabled=1)
    db.insert_usage_event(UsageEvent(user_id="alice", type="test", tags=["private-tag"]))
    old = db.list_companion_knowledge_cards("alice")
    monkeypatch.setattr(
        service,
        "_enumerate_user_targets",
        lambda: [
            ConsolidationTarget("alice", "shared"),
            ConsolidationTarget("bob", "shared"),
        ],
    )
    await service.start()
    try:
        async with asyncio.timeout(3):
            while "bob" not in service.get_status()["last_ticks"]:
                await asyncio.sleep(0.01)
    finally:
        await service.stop()
    assert "alice" not in service.get_status()["last_ticks"]  # nosec B101
    assert db.list_companion_knowledge_cards("alice") == old  # nosec B101
    assert db.topic_counts("alice") == 0  # nosec B101
    assert await service.trigger_consolidation("alice") is True  # nosec B101
    assert "alice" in service.get_status()["last_ticks"]  # nosec B101
    assert db.topic_counts("alice") == 1  # nosec B101


def test_rebuild_captures_inputs_under_its_publication_lock(owner_store, monkeypatch):
    db, service = owner_store
    capture, finish = Event(), Event()
    read_goals = db.list_companion_goals

    def pause_after_capture(user_id):
        goals = read_goals(user_id)
        capture.set()
        if not finish.wait(5):
            raise RuntimeError("derivation did not resume")
        return goals

    monkeypatch.setattr(db, "list_companion_goals", pause_after_capture)
    other = PersonalizationDB.for_path(db.db_path)
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(refresh, db, service, "explicit")
        try:
            assert capture.wait(4)  # nosec B101
            # A newer input writer cannot get ahead of an older in-flight derivation.
            with sqlite3.connect(db.db_path, timeout=0) as connection:
                with pytest.raises(sqlite3.OperationalError, match="locked"):
                    connection.execute("BEGIN IMMEDIATE")
        finally:
            finish.set()
        pending.result(timeout=5)
    other.create_companion_goal(user_id="alice", title="Newest goal", description=None, goal_type="manual")
    rebuild_companion_scope(user_id="alice", scope="knowledge", personalization_db=other)
    assert any("Newest goal" in card["summary"] for card in other.list_companion_knowledge_cards("alice"))  # nosec B101
