"""Regression checks for Slides persistence across writes and fresh SQLite handles."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier

import pytest

from tldw_Server_API.app.core.Slides.slides_db import SlidesDatabase, SlidesDatabaseError


def _create(db: SlidesDatabase, deck_id: str = "deck"):
    return db.create_presentation(
        presentation_id=deck_id,
        title="Deck",
        description=None,
        theme="black",
        marp_theme=None,
        settings=None,
        studio_data=None,
        slides="[]",
        slides_text="Deck",
        source_type="manual",
        source_ref=None,
        source_query=None,
        custom_css=None,
    )


def _durable_state(reader: sqlite3.Connection):
    return (
        reader.execute("SELECT id, version, title, deleted FROM presentations").fetchall(),
        reader.execute(
            "SELECT presentation_id, version, title, deleted, payload_json FROM presentations_versions ORDER BY version"
        ).fetchall(),
        reader.execute("SELECT entity_uuid, version, operation FROM sync_log ORDER BY change_id").fetchall(),
    )


def test_sync_failure_rolls_back_each_mutation_and_allows_same_retry(tmp_path):
    path = tmp_path / "Slides.db"
    db = SlidesDatabase(path, "tester")
    mutations = [
        ("create", lambda: _create(db)),
        (
            "update",
            lambda: db.update_presentation(
                presentation_id="deck", update_fields={"title": "Revised"}, expected_version=1
            ),
        ),
        ("delete", lambda: db.soft_delete_presentation("deck", 2)),
        ("restore", lambda: db.restore_presentation("deck", 3)),
    ]
    try:
        with closing(sqlite3.connect(path)) as reader:
            writer = db.get_connection()
            for version, (operation, mutate) in enumerate(mutations, 1):
                before = _durable_state(reader)
                writer.execute(
                    "CREATE TEMP TRIGGER reject_sync BEFORE INSERT ON sync_log "
                    "BEGIN SELECT RAISE(ABORT, 'forced sync failure'); END"
                )
                with pytest.raises((SlidesDatabaseError, sqlite3.IntegrityError), match="forced sync failure"):
                    mutate()
                assert _durable_state(reader) == before
                writer.execute("DROP TRIGGER reject_sync")

                mutate()
                rows, snapshots, events = _durable_state(reader)
                title = "Deck" if version == 1 else "Revised"
                current = ("deck", version, title, int(operation == "delete"))
                assert rows == [current]
                assert len(snapshots) == len(events) == version
                assert snapshots[-1][:4] == current
                assert json.loads(snapshots[-1][4])["version"] == version
                assert events[-1] == ("deck", version, operation)
    finally:
        db.close_connection()


def test_memory_instances_and_new_thread_have_independent_usable_schemas():
    first = SlidesDatabase(":memory:", "first")
    second = SlidesDatabase(":memory:", "second")

    def create_in_worker():
        try:
            return _create(first).id
        finally:
            first.close_connection()

    try:
        assert _create(first).id == _create(second).id == "deck"
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(create_in_worker).result() == "deck"
    finally:
        first.close_connection()
        second.close_connection()


def test_reopening_same_path_and_concurrently_initializing_replacement(tmp_path):
    path = tmp_path / "Slides.db"
    db = SlidesDatabase(path, "tester")
    try:
        _create(db, "original")
        db.close_connection()
        assert db.get_presentation_by_id("original").version == 1
        db.close_connection()
        path.rename(tmp_path / "old.db")
        barrier = Barrier(2)

        def write_new_file(deck_id: str):
            barrier.wait(timeout=10)
            try:
                _create(db, deck_id)
            finally:
                db.close_connection()

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(write_new_file, ("first", "second")))
        assert db.get_presentation_by_id("first").version == 1
        assert db.get_presentation_by_id("second").version == 1
    finally:
        db.close_connection()


def test_warm_reads_do_not_repeat_schema_checks(monkeypatch):
    db = SlidesDatabase(":memory:", "tester")
    try:
        _create(db)
        monkeypatch.setattr(db, "_schema_is_complete", lambda conn: pytest.fail("repeated schema check"))
        for _ in range(3):
            assert db.get_presentation_by_id("deck").version == 1
    finally:
        db.close_connection()
