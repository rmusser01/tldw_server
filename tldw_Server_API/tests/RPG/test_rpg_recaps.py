"""Only reviewed recaps of committed event ranges become persistent memory."""

from dataclasses import asdict

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGValidationError
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit


def note(text):
    return {"event_type": "note.added", "event_payload": {"note_id": text, "text": text}}


async def test_recap_ranges_editing_and_persistence():
    service = RPGService(repo=RPGRepository.initialized(CharactersRAGDB(":memory:", "recaps")), owner_user_id=1)
    campaign = service.create_campaign("Tide", None, "fate", "campaign")
    sid = service.create_session(campaign.id, "River", "fate", "first").id
    with pytest.raises(RPGValidationError):
        service.draft_recap(sid, 1, 1)
    service.record_events(sid, [note("Upriver"), note("Found an island")], "user", 0, "notes")
    service.record_events(sid, [note("Unapproved")], "model", 2, "proposal")
    draft = service.draft_recap(sid, 2, 2)
    assert draft == service.draft_recap(sid, 2, 2)
    assert "Found an island" in draft["text"] and "Upriver" not in draft["text"]
    assert "Unapproved" not in draft["text"]
    assert draft.pop("base_event_sequence") == 2
    assert not service.get_snapshot(sid).snapshot.memory
    payload = dict(draft, recap_id="a", text="Our crew reached the island")
    accepted = {"event_type": "recap.accepted", "event_payload": payload}
    for change in ({"source_session_id": sid + 1}, {"end": 99}, {"text": " "}, {"text": "a"*2401}):
        with pytest.raises(RPGValidationError):
            service.record_events(sid, [dict(accepted, event_payload=payload | change)], "user", 2, "invalid")
    service.record_events(sid, [note("Landed")], "user", 2, "late")
    with pytest.raises(RPGConflictError):
        service.record_events(sid, [accepted], "user", 2, "stale")
    with pytest.raises(RPGValidationError):
        service.record_events(sid, [accepted], "model", 3, "fake")
    service.record_events(sid, [accepted], "user", 3, "accept")
    replacement = dict(payload, recap_id="b", text="We reached Gull Island")
    service.record_events(sid, [dict(accepted, event_payload=replacement)], "user", 4, "revise")
    current = service.get_snapshot(sid)
    assert current.snapshot.memory == [replacement]
    assert service.rebuild_snapshot(sid, idempotency_key="rebuild").snapshot.snapshot_json == asdict(current.snapshot)
    sid2 = service.create_session(campaign.id, "Day two", "fate", "second",
                                  continue_from=(sid, service.get_snapshot(sid).snapshot_version)).id
    assert service.get_snapshot(sid2).snapshot.memory == [replacement]
    context = await service.build_context(sid2, max_chars=1000)
    assert "Gull Island" in context.text and "Unapproved" not in context.text and len(context.text) <= 1000
