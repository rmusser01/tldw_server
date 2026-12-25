"""Review boundaries and provenance of durable campaign entries."""

from dataclasses import asdict

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit


async def test_journal_is_owner_reviewed_and_carries_source_through_continuation():
    service = RPGService(repo=RPGRepository.initialized(CharactersRAGDB(":memory:", "journal")), owner_user_id=1)
    campaign = service.create_campaign("Road", None, "fate", "campaign")
    sid = service.create_session(campaign.id, "Pier", "fate", "open").id
    data = {"entry_id": "e1", "kind": "Promise", "text": "Return Ada's bell", "resolved": False}
    event = {"event_type": "journal.upserted", "event_payload": data}
    for source in ("model", "mcp", "import"):
        with pytest.raises(RPGValidationError):
            service.record_events(sid, [event], source, 0, source)
    for patch in ({"kind": "bogus"}, {"text": " "}, {"text": "a" * 1001}, {"source_session_id": 33}):
        with pytest.raises(RPGValidationError):
            service.record_events(sid, [dict(event, event_payload={**data, **patch})], "user", 0, "invalid")
    note = {"event_type": "note.added", "event_payload": {"note_id": "n", "text": "Private note"}}
    for _ in range(2):
        service.record_events(sid, [note, event], "user", 0, "record")
    state = service.get_snapshot(sid)
    entry = {**data, "source_session_id": sid, "sequence_number": 2}
    assert state.snapshot.journal == {"e1": entry}
    assert service.rebuild_snapshot(sid, idempotency_key="rebuild").snapshot.snapshot_json == asdict(state.snapshot)
    child = service.create_session(campaign.id, "Day two", "fate", "child",
                                   continue_from=(sid, service.get_snapshot(sid).snapshot_version)).id
    assert service.get_snapshot(child).snapshot.journal == {"e1": entry}
    context = await service.build_context(child, max_chars=500, query="Ada")
    assert "Return Ada's bell" in context.text and "Private note" not in context.text
    more = dict(event, event_payload={**data, "entry_id": "e2", "text": "x" * 1000})
    service.record_events(child, [more], "user", 0, "long")
    bounded = await service.build_context(child, max_chars=1000, query="Ada")
    assert len(bounded.text) <= 1000 and "journal" in bounded.diagnostics["omitted_sections"]
    service.record_events(child, [dict(event, event_payload={**data, "resolved": True})], "user", 1, "close")
    assert service.get_snapshot(child).snapshot.journal["e1"]["resolved"]
    assert service.get_snapshot(sid).snapshot.journal == {"e1": entry}
