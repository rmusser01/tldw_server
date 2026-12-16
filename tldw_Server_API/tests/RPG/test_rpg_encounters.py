"""Encounters survive review, branches and replay without double spending."""

from dataclasses import asdict

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit


def change(action, **fields):
    return {"event_type": f"encounter.{action}", "event_payload": {"encounter_id": "storm", **fields}}


@pytest.fixture
def game():
    repo = RPGRepository.initialized(CharactersRAGDB(":memory:", "encounter"))
    service = RPGService(repo=repo, owner_user_id=47)
    campaign = service.create_campaign("Fog", None, "fate", "campaign")
    sid = service.create_session(campaign.id, "The ridge", "fate", "scene").id
    sheet = {"system": "fate", "level": 1, "attributes": {"Notice": 1}, "abilities": [],
             "resources": {"fate_points": {"maximum": 3, "current": 2}}}
    service.record_events(sid, [
        {"event_type": "actor.upserted", "event_payload": {"actor_id": key, "name": key, "sheet": sheet}}
        for key in ("a", "b", "c")
    ], "user", 0, "party")
    return service, campaign.id, sid


def test_encounter_skips_unavailable_and_expires_conditions_after_wrap(game):
    service, campaign, sid = game
    opening = [change("started", order=["b", "a", "c"]),
               change("condition", actor_id="c", name="Distracted", rounds=1),
               change("availability", actor_id="a", available=False)]
    first = service.record_events(sid, opening, "user", 3, "open")
    assert service.record_events(sid, opening, "user", 3, "open") == first
    service.record_events(sid, [change("advanced")], "user", 6, "next")
    current = service.get_snapshot(sid)
    assert current.snapshot.encounter["current"] == "c"
    assert current.snapshot.encounter["conditions"][0]["expires_round"] == 2
    child = service.create_session(campaign, "Later", "fate", "resume", continue_from=(sid, current.snapshot_version))
    assert service.get_snapshot(child.id).snapshot.encounter == current.snapshot.encounter
    service.record_events(child.id, [change("advanced")], "user", 0, "advance")
    state = service.get_snapshot(child.id).snapshot
    assert state.encounter["round"] == 2 and state.encounter["current"] == "b"
    assert not state.encounter["conditions"]
    assert service.rebuild_snapshot(child.id, idempotency_key="replay").snapshot.snapshot_json == asdict(state)
    assert service.get_snapshot(sid) == current
    end = service.record_events(sid, [change("ended")], "user", 7, "end")
    assert service.record_events(sid, [change("ended")], "user", 7, "end") == end
    assert not service.get_snapshot(sid).snapshot.encounter["active"]
    with pytest.raises(RPGValidationError):
        service.record_events(sid, [change("advanced")], "user", 8, "after")


def test_spend_requires_review_and_is_applied_only_once(game):
    service, _, sid = game
    spend = change("spend", actor_id="b", resource="fate_points", amount=2)
    service.record_events(sid, [change("started", order=["b", "c"])], "user", 3, "open")
    pending = service.record_events(sid, [spend], "model", 4, "spend").proposal
    assert service.get_snapshot(sid).snapshot.actors["b"]["sheet"]["resources"]["fate_points"]["current"] == 2
    applied = service.apply_proposal(sid, pending.id, 4, "apply")
    assert service.apply_proposal(sid, pending.id, 4, "apply") == applied
    assert service.get_snapshot(sid).snapshot.actors["b"]["sheet"]["resources"]["fate_points"]["current"] == 0
    for source in ("user", "model"):
        with pytest.raises(RPGValidationError):
            service.record_events(sid, [change("advanced"), spend], source, 5, "again")
    assert service.get_snapshot(sid).snapshot.encounter["current"] == "b"


@pytest.mark.parametrize("event", [
    change("started", order=["a", "a"]), change("started", order=["missing"]),
    change("availability", actor_id="a", available=False),
    change("condition", actor_id="a", name="Cold", rounds=True),
    change("advanced", encounter_id="other"), change("advanced", round=5),
    change("spend", actor_id="b", resource="fate_points", amount=1),
])
def test_invalid_encounter_batch_is_atomic(game, event):
    service, _, sid = game
    start = [change("started", order=["a"])] if event["event_type"] != "encounter.started" else []
    with pytest.raises(RPGValidationError):
        service.record_events(sid, [*start, event], "user", 3, "invalid")
    assert service.get_snapshot(sid).last_event_sequence == 3
