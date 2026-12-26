"""Cross-session continuity, provenance, isolation and replay."""

from dataclasses import asdict

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGNotFoundError
from tldw_Server_API.app.core.RPG.models import RPGSnapshotState
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit


def test_independent_continuation_and_rebuild() -> None:
    """A retry never copies later changes and replay starts at the pinned baseline."""
    repo = RPGRepository.initialized(CharactersRAGDB(":memory:", "rpg-continuation"))
    service = RPGService(repo=repo, owner_user_id=42)
    campaign = service.create_campaign("Tides", None, "fate", "campaign")
    parent = service.create_session(campaign.id, "Port", "fate", "first")
    data = [
        ("actor.upserted", "actor_id"),
        ("inventory.item.upserted", "item_id"),
        ("location.upserted", "location_id"),
        ("faction.upserted", "faction_id"),
        ("clock.updated", "clock_id"),
        ("npc.upserted", "npc_id"),
        ("quest.upserted", "quest_id"),
        ("scene.updated", "scene_id"),
        ("ruling.added", "ruling_id"),
        ("roll.recorded", "roll_id"),
        ("rule.reference.added", "reference_id"),
        ("note.added", "note_id"),
    ]
    events = [{"event_type": kind, "event_payload": {field: "one", "name": "Old"}} for kind, field in data]
    service.record_events(parent.id, events, "user", 0, "state")
    change = [{"event_type": "actor.upserted", "event_payload": {"actor_id": "one", "name": "New"}}]
    service.record_events(parent.id, change, "model", len(events), "pending")

    def continuation() -> int:
        return service.create_session(campaign.id, "Sea", "fate", "next", continue_from=(parent.id, 1)).id

    child = continuation()
    initial = service.get_snapshot(child)
    assert initial.last_event_sequence == initial.snapshot_version == 0
    assert initial.diagnostics["continued_from"] == {"session_id": parent.id, "snapshot_version": 1}
    state = initial.snapshot
    assert state.actors["one"]["name"] == "Old"
    for group in (
        state.inventory,
        state.factions,
        state.locations,
        state.npcs,
        state.quests,
        state.clocks,
        state.unresolved_rulings,
    ):
        assert group["one"]["name"] == "Old"
    assert state.scene["scene_id"] == "one"
    assert not (state.rolls or state.notes or state.rules_references or service.list_proposals(child)[0])
    service.record_events(parent.id, change, "user", len(events), "advance")
    assert continuation() == child
    assert service.get_snapshot(child) == initial
    service.record_events(child, [events[-1]], "user", 0, "new-note")
    expected = service.get_snapshot(child).snapshot
    assert expected.notes and expected.actors["one"]["name"] == "Old"
    rebuilt = service.rebuild_snapshot(child, idempotency_key="rebuild")
    assert rebuilt.snapshot.snapshot_json == asdict(expected)
    assert service.get_snapshot(child, 0) == initial
    fresh = service.create_session(campaign.id, "Fresh", "fate", "fresh")
    assert service.get_snapshot(fresh.id).snapshot == RPGSnapshotState()


def test_invalid_sources_do_not_create_sessions() -> None:
    """Hide inaccessible sources, reject stale cursors and preserve retry identity."""
    repo = RPGRepository.initialized(CharactersRAGDB(":memory:", "rpg-isolation"))
    service = RPGService(repo=repo, owner_user_id=42)
    campaign = service.create_campaign("Mine", None, "fate", "mine")
    source = service.create_session(campaign.id, "Original", "fate", "source")
    for owner in (42, 43):
        other = RPGService(repo=repo, owner_user_id=owner)
        target = other.create_campaign("Other", None, "fate", "other")
        with pytest.raises(RPGNotFoundError):
            other.create_session(target.id, "Copy", "fate", "copy", continue_from=(source.id, 0))
        assert other.list_sessions(campaign_id=target.id)[1] == 0
    with pytest.raises(RPGConflictError, match="stale"):
        service.create_session(campaign.id, "Copy", "fate", "copy", continue_from=(source.id, 2))
    with pytest.raises(RPGConflictError, match="adapter"):
        service.create_session(campaign.id, "Copy", "pf2e", "copy", continue_from=(source.id, 0))
    with pytest.raises(RPGConflictError, match="idempotency"):
        service.create_session(campaign.id, "Original", "fate", "source", continue_from=(source.id, 0))
    assert service.list_sessions(campaign_id=campaign.id)[1] == 1
