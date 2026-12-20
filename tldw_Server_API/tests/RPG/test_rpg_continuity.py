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


def test_branch_preserves_checkpoint_rolls_but_never_party_access_or_later_events():
    """Branching can select history without weakening current-head continuation."""
    from tldw_Server_API.app.core.RPG.dice import DiceRoller
    from tldw_Server_API.app.core.RPG.mechanics import RollRequest
    from tldw_Server_API.app.core.RPG.party import PartyService

    repo = RPGRepository.initialized(CharactersRAGDB(":memory:", "branch"))
    gm = RPGService(repo=repo, owner_user_id=1)
    campaign = gm.create_campaign("Port", None, "fate", "campaign")
    source = gm.create_session(campaign.id, "Harbor", "fate", "session")
    party = PartyService(gm)
    party.grant(source.id, 2, "spectator", [], party.roster(source.id)["version"], "invite")
    gm.resolve_roll(
        source.id,
        RollRequest(expression="1d6", expected_last_event_sequence=0),
        "user",
        "die",
        roller=DiceRoller(injected_values=[4]),
    )
    checkpoint = gm.get_snapshot(source.id)
    gm.record_events(
        source.id, [{"event_type": "quest.upserted", "event_payload": {"quest_id": "future"}}], "user", 1, "later"
    )

    def branch():
        return gm.create_session(campaign.id, "Alternate", "fate", "fork", branch_from=(source.id, 1))

    child = branch()
    assert child.id != source.id and child.linked_chat_id is None
    initial = gm.get_snapshot(child.id)
    assert initial.snapshot_version == initial.last_event_sequence == 0
    assert initial.snapshot.rolls == checkpoint.snapshot.rolls and initial.snapshot.rolls[0]["result"]["total"] == 4
    assert initial.diagnostics["branched_from"]["last_event_sequence"] == 1
    assert not initial.snapshot.quests
    assert gm.rebuild_snapshot(child.id, idempotency_key="rebuild").snapshot.snapshot_json == asdict(initial.snapshot)
    assert branch().id == child.id and "future" in gm.get_snapshot(source.id).snapshot.quests
    with pytest.raises(RPGNotFoundError):
        party.view(child.id, 2)
    with pytest.raises(RPGNotFoundError):
        RPGService(repo=repo, owner_user_id=2).create_session(
            campaign.id, "Copy", "fate", "stolen", branch_from=(source.id, 1)
        )
    with pytest.raises(RPGNotFoundError):
        gm.create_session(campaign.id, "Copy", "fate", "missing", branch_from=(source.id, 99))
    with pytest.raises(RPGConflictError):
        gm.create_session(campaign.id, "Alternate", "fate", "fork", branch_from=(source.id, 0))
    with pytest.raises(RPGConflictError):
        gm.create_session(campaign.id, "Alternate", "fate", "stale", continue_from=(source.id, 1))
