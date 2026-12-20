"""Committed quest progression, repeat submissions and independent continuations."""

from dataclasses import asdict

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.models import RPGSnapshotState
from tldw_Server_API.app.core.RPG.reducer import reduce_events
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit


def event(kind, **payload):
    return {"event_type": kind, "event_payload": payload, "source_type": "user"}


guild = event("faction.upserted", faction_id="g", name="Guild")
plan = event("quest.planned", quest_id="a", title="Cross", steps=["Find boat", "Row"], faction_id="g", reward=3)
first = event("quest.step.completed", quest_id="a", step=0)
last = event("quest.step.completed", quest_id="a", step=1)


def test_objectives_gate_completion_and_pay_reputation_once():
    db = CharactersRAGDB(":memory:", "progress")
    service = RPGService(repo=RPGRepository.initialized(db), owner_user_id=1)
    campaign = service.create_campaign("Harbor", None, "fate", "c")
    sid = service.create_session(campaign.id, "Arrival", "fate", "s").id
    dependent = event("quest.planned", quest_id="b", title="Land", steps=["Dock"], requires="a")
    dock = event("quest.step.completed", quest_id="b", step=0)
    service.record_events(sid, [guild, plan, dependent], "user", 0, "start")
    for premature in (last, dock, plan):
        with pytest.raises(RPGValidationError):
            service.record_events(sid, [premature], "user", 3, "skip")
    service.record_events(sid, [first], "user", 3, "first")
    assert service.get_snapshot(sid).snapshot.factions["g"].get("reputation", 0) == 0
    for _ in range(2):
        service.record_events(sid, [last], "user", 4, "finish")
    state = service.get_snapshot(sid)
    assert state.snapshot.quests["a"]["status"] == "completed"
    assert state.snapshot.factions["g"]["reputation"] == 3
    assert service.rebuild_snapshot(sid, idempotency_key="rebuild").snapshot.snapshot_json == asdict(state.snapshot)
    child = service.create_session(
        campaign.id, "Port", "fate", "next", continue_from=(sid, service.get_snapshot(sid).snapshot_version)
    ).id
    with pytest.raises(RPGValidationError):
        service.record_events(child, [last], "user", 0, "second-reward")
    service.record_events(
        child, [dock, event("faction.reputation.changed", faction_id="g", delta=-1, reason="Late")], "user", 0, "dock"
    )
    assert service.get_snapshot(child).snapshot.factions["g"]["reputation"] == 2
    assert service.get_snapshot(sid).snapshot.factions["g"]["reputation"] == 3


@given(st.integers(min_value=-50, max_value=50).filter(bool))
def test_progression_is_deterministic_and_does_not_mutate_its_input(delta):
    base = reduce_events(RPGSnapshotState(), [guild])
    events = [event("faction.reputation.changed", faction_id="g", delta=delta, reason="Toll"), plan, first, last]
    assert reduce_events(base, events).factions["g"]["reputation"] == delta + 3
    assert reduce_events(base, events) == reduce_events(base, events)
    assert "reputation" not in base.factions["g"]


@pytest.mark.parametrize(
    "invalid",
    [
        event("quest.planned", quest_id="x", title="Bad", steps=[]),
        event("quest.planned", quest_id="x", title="Bad", steps=["Wait"], requires="x"),
        event("quest.planned", quest_id="x", title="Bad", steps=["Wait"], reward=4),
        event("quest.step.completed", quest_id="a", step=False),
        event("faction.reputation.changed", faction_id="g", delta=1, reason=""),
        dict(first, source_type="model"),
    ],
)
def test_rejects_malformed_or_unauthorized_progress(invalid):
    base = reduce_events(RPGSnapshotState(), [guild, plan])
    with pytest.raises(RPGValidationError):
        reduce_events(base, [invalid])
