"""Versioned custom games validate a declarative dice rule and preserve old sessions."""

from dataclasses import asdict

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.dice import DiceRoller
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGValidationError
from tldw_Server_API.app.core.RPG.mechanics import CheckRequest
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit
FIRST = {"name": "Tidekeepers", "version": 1, "dice": "2d6", "attributes": ["Wind", "Water"], "comparison": "at_least"}


def test_rules_versions_are_immutable_and_follow_branches():
    service = RPGService(repo=RPGRepository.initialized(CharactersRAGDB(":memory:", "homebrew")), owner_user_id=1)
    cid = service.create_campaign("The sea", None, "fate", "new").id

    def select(version, rules, key="choose"):
        return service.update_campaign(cid, expected_version=version, change_rules=True,
                                       custom_rules=rules, idempotency_key=key).campaign

    original = service.create_session(cid, "Day zero", "fate", "old")
    assert select(1, FIRST).settings["custom_rules"] == FIRST
    assert select(1, FIRST).version == 2
    assert not service.get_snapshot(original.id).snapshot.custom_rules
    first = service.create_session(cid, "Day one", "fate", "first")
    with pytest.raises(RPGConflictError):
        select(2, FIRST | {"comparison": "at_most"}, "conflict")
    second = FIRST | {"version": 2, "comparison": "at_most"}
    select(2, second, "next")
    later = service.create_session(cid, "Day two", "fate", "second")
    for sid, expected in ((first.id, True), (later.id, False)):
        sheet = {"system": "custom", "attributes": {"Wind": 2, "Water": 1}, "abilities": [], "level": 1,
                 "resources": {"points": {"current": 2, "maximum": 4}}}
        actor = {"actor_id": "p", "name": "Ada", "sheet": sheet}
        service.record_events(sid, [{"event_type": "actor.upserted", "event_payload": actor}], "user", 0, "actor")
        command = CheckRequest(actor_id="p", attribute="Wind", check_label="Travel", dc=7, expected_last_event_sequence=1)
        result = service.resolve_roll(sid, command, "user", "test", roller=DiceRoller(injected_values=[4, 3]))["result"]
        assert result["success"] is expected and result["roll"]["total"] == 9
        assert result["details"]["version"] == (1 if expected else 2)
        current = service.get_snapshot(sid)
        assert service.rebuild_snapshot(sid, idempotency_key="fix").snapshot.snapshot_json == asdict(current.snapshot)
    child = service.create_session(cid, "Day three", "fate", "branch",
                                   continue_from=(first.id, service.get_snapshot(first.id).snapshot_version))
    assert service.get_snapshot(child.id).snapshot.custom_rules == FIRST
    select(3, None, "restore")
    assert not service.get_snapshot(service.create_session(cid, "Default", "fate", "reset").id).snapshot.custom_rules


@pytest.mark.parametrize("bad", [{"dice":"1d6+1"}, {"dice":"1d0"}, {"dice":"1d101"}, {"dice":"21d6"},
                                 {"attributes":["x", "x"]}, {"script": "invalid"}, {"version": True},
                                 {"comparison":"other"}, {"name": ""}, {"attributes": []}])
def test_invalid_definitions_are_rejected(bad):
    from tldw_Server_API.app.core.RPG.custom_rules import definition
    with pytest.raises(RPGValidationError):
        definition(FIRST | bad)


async def test_original_game_does_not_claim_base_adapter_citations():
    service = RPGService(repo=RPGRepository.initialized(CharactersRAGDB(":memory:", "citations")), owner_user_id=2)
    cid = service.create_campaign("Sky", None, "fate", "campaign").id
    service.update_campaign(cid, expected_version=1, change_rules=True, custom_rules=FIRST, idempotency_key="rules")
    sid = service.create_session(cid, "Morning", "fate", "session").id
    result = await service.lookup_rules(sid, "flying")
    assert not result.results


def test_custom_difficulty_uses_the_whole_dice_pool():
    service = RPGService(repo=RPGRepository.initialized(CharactersRAGDB(":memory:", "pool")), owner_user_id=1)
    cid = service.create_campaign("Clouds", None, "dnd5e_srd", "c").id
    standard = service.create_session(cid, "Normal", "dnd5e_srd", "normal")
    service.update_campaign(cid, expected_version=1, change_rules=True,
                            custom_rules=FIRST | {"dice": "20d100"}, idempotency_key="rules")
    custom = service.create_session(cid, "High", "dnd5e_srd", "high")
    command = CheckRequest(check_label="Fly", dc=1000, expected_last_event_sequence=0)
    result = service.resolve_roll(custom.id, command, "user", "pool", roller=DiceRoller(injected_values=[50] * 20))
    assert result["result"]["success"] and result["result"]["margin"] == 0
    with pytest.raises(RPGValidationError):
        service.resolve_roll(standard.id, command, "user", "normal")
