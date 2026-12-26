"""Shared SQLite and PostgreSQL checks for bounded tag and source graphs."""

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.Notes_Graph.graph_models import EdgeType, NoteGraphRequest
from tldw_Server_API.app.core.Notes_Graph.graph_service import NoteGraphService


def assert_filtered_graph_seeds(
    db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
    filter_kind: str,
) -> None:
    """Exercise the service and its actual bounded seed queries on an owner's notes."""
    service = NoteGraphService(user_id=db.ctx.client_id, db=db)
    keyword = db.add_keyword("Reading")
    character = db.add_character_card({"name": "Graph seed reader"})
    conversation = db.add_conversation(
        {"character_id": character, "title": "Lecture", "source": "youtube", "external_ref": "video:123"}
    )
    assert keyword is not None and conversation is not None

    # Insert the tied rows in reverse id order. A newer match takes the first
    # slot despite having the largest id, leaving one slot for the tie.
    low, high, newest = (f"00000000-0000-4000-8000-{i:012d}" for i in (1, 2, 3))
    for note in (high, low, newest):
        timestamp = "2026-01-01T01:00:00.000Z" if note == newest else "2026-01-01T00:00:00.000Z"
        monkeypatch.setattr(db.ctx, "utc_now_iso", lambda value=timestamp: value)
        db.add_note(note_id=note, title=f"Match {note}", content="body", conversation_id=conversation)
        db.link_note_to_keyword(note, keyword)

    monkeypatch.setattr(db.ctx, "utc_now_iso", lambda: "2026-01-02T00:00:00.000Z")
    trashed = db.add_note(title="Trashed", content="body", conversation_id=conversation)
    assert trashed is not None
    db.link_note_to_keyword(trashed, keyword)
    db.soft_delete_note(trashed, expected_version=1)

    monkeypatch.setattr(db.ctx, "utc_now_iso", lambda: "2026-01-03T00:00:00.000Z")
    unrelated = [db.add_note(title=f"Recent {i}", content="body") for i in range(4)]
    assert set(db.get_all_note_ids_for_graph(limit=4)) == set(unrelated)

    expected = [newest, low]
    if filter_kind == "tag":
        for tag in ("rEAding", "tag:Reading"):
            assert db.get_note_ids_by_tag_for_graph(tag, include_deleted=False, limit=2) == expected
            request = NoteGraphRequest(tag=tag, edge_types=[EdgeType.manual], max_nodes=2)
            assert {node.id for node in service.generate_graph(request).nodes} == set(expected)

        db.soft_delete_keyword(keyword, expected_version=1)
        assert db.get_note_ids_by_tag_for_graph("tag:Reading", limit=2) == []
    else:
        for source in ("youtube", "source:youtube", "source:youtube:video:123"):
            assert db.get_note_ids_by_source_for_graph(source, include_deleted=False, limit=2) == expected
            request = NoteGraphRequest(source=source, edge_types=[EdgeType.manual], max_nodes=2)
            assert {node.id for node in service.generate_graph(request).nodes} == set(expected)

        assert db.get_note_ids_by_source_for_graph("source:youtube:other", limit=2) == []
