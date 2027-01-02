"""Bundled character sheets are validated before an event, proposal or dice result."""

from copy import deepcopy
from dataclasses import asdict

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.mechanics import CheckRequest
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit


@pytest.fixture(params=["dnd5e_srd", "pf2e", "fate"])
def party(request):
    system = request.param
    service = RPGService(repo=RPGRepository.initialized(CharactersRAGDB(":memory:", "sheets")), owner_user_id=1)
    campaign = service.create_campaign("Islands", None, system, "new")
    session = service.create_session(campaign.id, "Coast", system, "session")
    attribute = "Notice" if system == "fate" else "wis"
    attrs = {"Notice": 3} if system == "fate" else dict.fromkeys(
        ["str", "dex", "con", "int", "wis", "cha"], 16 if system == "dnd5e_srd" else 3
    )
    resource = "fate_points" if system == "fate" else "hp"
    sheet = {"system": system, "attributes": attrs, "level": 2, "abilities": ["Pathfinding"],
             "resources": {resource: {"current": 2, "maximum": 4}}}
    actor = {"actor_id": "guide", "name": "Pip", "sheet": sheet}
    yield service, session, {"event_type": "actor.upserted", "event_payload": actor}, resource, attribute


def test_sheet_progress_history_and_check(party):
    service, session, event, resource, attribute = party
    service.record_events(session.id, [event], "user", 0, "first")
    advanced = deepcopy(event)
    sheet = advanced["event_payload"]["sheet"]
    sheet["resources"][resource]["current"] = 1
    sheet["level"] = 3
    service.record_events(session.id, [advanced], "user", 1, "next")
    assert service.get_snapshot(session.id, 1).snapshot.actors["guide"]["sheet"]["level"] == 2
    child = service.create_session(session.campaign_id, "Woods", session.adapter_key, "child",
                                   continue_from=(session.id, 2))
    assert service.get_snapshot(child.id).snapshot.actors["guide"]["sheet"] == sheet
    target = {"ladder_target": 2} if session.adapter_key == "fate" else {"dc": 12}
    command = CheckRequest(actor_id="guide", attribute=attribute, check_label="Observe",
                           expected_last_event_sequence=2, **target)
    result = service.resolve_roll(session.id, command, "user", "observe")
    assert result["result"]["roll"]["modifier"] == 3
    assert result["result"]["details"]["actor_id"] == "guide"
    assert service.resolve_roll(session.id, command, "user", "observe") == result
    final = service.get_snapshot(session.id).snapshot
    assert service.rebuild_snapshot(session.id, idempotency_key="repair").snapshot.snapshot_json == asdict(final)


@pytest.mark.parametrize("issue", ["overflow", "level", "wrong_system", "unknown", "malformed", "boolean"])
def test_invalid_sheets_cannot_be_proposed_or_written(party, issue):
    service, session, event, resource, attr = party
    sheet = event["event_payload"]["sheet"]
    if issue == "overflow":
        sheet["resources"][resource]["current"] = 10
    if issue == "level":
        sheet["level"] = -1
    if issue == "wrong_system":
        sheet["system"] = "pf2e" if session.adapter_key != "pf2e" else "dnd5e_srd"
    if issue == "unknown":
        sheet["other"] = 1
    if issue == "malformed":
        sheet["attributes"][attr] = 99
    if issue == "boolean":
        sheet["level"] = True
    for source in ("user", "model"):
        with pytest.raises(RPGValidationError):
            service.record_events(session.id, [event], source, 0, "bad")
    assert not service.list_proposals(session.id)[0]
    assert not service.get_snapshot(session.id).snapshot.actors


def test_sheet_check_rejects_overrides_and_missing_attribute(party):
    service, session, event, _, attr = party
    service.record_events(session.id, [event], "user", 0, "actor")
    target = {"ladder_target": 1} if session.adapter_key == "fate" else {"dc": 12}
    for override in ({"modifier": 5}, {"skill_bonus": 4}, {"roll_expression": "1d6"},
                     {"attribute": "unknown"}, {"actor_id": "unknown"}, {"actor_id": None}):
        command = CheckRequest(**({"actor_id": "guide", "attribute": attr, "check_label": "Observe",
                                   "expected_last_event_sequence": 1} | target | override))
        with pytest.raises(RPGValidationError):
            service.resolve_roll(session.id, command, "user", "bad")
    assert not service.get_snapshot(session.id).snapshot.rolls
