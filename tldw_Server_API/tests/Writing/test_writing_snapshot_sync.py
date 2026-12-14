"""Sync-visible writing revisions during snapshot replacement."""

from collections.abc import Iterator
from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB, InputError

pytestmark = pytest.mark.integration

_SNAPSHOT = {
    "sessions": [{"name": "Draft", "id": "draft", "payload": {"text": "start"}}],
    "templates": [{"name": "Page", "payload": {"font": "mono"}}],
    "themes": [{"name": "Night", "class_name": "night", "css": ".night{}"}],
}


@pytest.fixture
def db(tmp_path: Path) -> Iterator[CharactersRAGDB]:
    database = CharactersRAGDB(str(tmp_path / "writing.db"), client_id="writer")
    try:
        database.import_writing_snapshot(mode="merge", **_SNAPSHOT)
        yield database
    finally:
        database.close_all_connections()


@pytest.mark.parametrize("kind", ["sessions", "templates", "themes"])
def test_replacement_and_merge_emit_distinct_versions(db: CharactersRAGDB, kind: str) -> None:
    """Each delete and restore is observable, even within the same replacement."""
    db.import_writing_snapshot(mode="replace", sessions=[], templates=[], themes=[])
    db.import_writing_snapshot(mode="replace", sessions=[], templates=[], themes=[])
    db.import_writing_snapshot(mode="replace", **_SNAPSHOT)
    db.import_writing_snapshot(mode="merge", **_SNAPSHOT)
    db.import_writing_snapshot(mode="replace", **_SNAPSHOT)

    history = db.get_sync_log_entries(entity_type=f"writing_{kind}")
    assert len({event["entity_id"] for event in history}) == 1
    assert [(event["operation"], event["version"]) for event in history] == [
        ("create", 1),
        ("delete", 2),
        ("update", 3),
        ("update", 4),
        ("delete", 5),
        ("update", 6),
    ]
    for event in history:
        assert event["payload"]["version"] == event["version"]
        assert bool(event["payload"]["deleted"]) == (event["operation"] == "delete")


def test_replacement_failure_rolls_back_versions_and_events(db: CharactersRAGDB) -> None:
    """Fail on the last entity after the deletions and two restorations."""
    cursor = db.get_latest_sync_log_change_id()
    broken = {**_SNAPSHOT, "themes": [{"name": " "}]}
    with pytest.raises(InputError, match="Theme name"):
        db.import_writing_snapshot(mode="replace", **broken)
    assert db.get_sync_log_entries(since_change_id=cursor) == []
    assert db.get_writing_session("draft")["version"] == 1
    assert db.get_writing_template_by_name("Page")["version"] == 1
    assert db.get_writing_theme_by_name("Night")["version"] == 1
