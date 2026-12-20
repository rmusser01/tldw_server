"""A solo oracle consumes one authoritative die per accepted command."""

import json
from dataclasses import asdict

import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.dice import DiceRoller
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGValidationError
from tldw_Server_API.app.core.RPG.mechanics import RollRequest, resolve_command
from tldw_Server_API.app.core.RPG.party import PartyService
from tldw_Server_API.app.core.RPG.rules.adapters import build_default_adapter_registry
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit
QUESTION = {"kind": "question", "prompt": "Is the lock rusted?", "chance": 50, "chaos": 5}


def command(oracle, expression="1d100"):
    return RollRequest(expected_last_event_sequence=0, expression=expression, oracle=oracle)


def outcome(value, oracle, expression="1d100"):
    adapter = build_default_adapter_registry().get("fate")
    return resolve_command(command(oracle, expression), adapter, DiceRoller(injected_values=[value]))


@pytest.mark.parametrize("die,answer", [(10, "Exceptional yes"), (11, "Yes · Twist"), (50, "Yes"),
                                        (51, "No"), (55, "No · Twist"), (66, "No"), (91, "Exceptional no")])
def test_oracle_boundaries(die, answer):
    assert outcome(die, QUESTION)["answer"] == answer


@given(chance=st.integers(5, 95), chaos=st.integers(1, 9), die=st.integers(1, 100))
def test_question_odds_match_outcome(chance, chaos, die):
    result = outcome(die, dict(QUESTION, chance=chance, chaos=chaos))
    odds = max(5, min(95, chance + (chaos - 5) * 5))
    assert result["odds"] == odds and ("yes" in result["answer"].lower()) == (die <= odds)


def test_scene_tables_and_invalid_oracle_inputs():
    scene = {"kind": "scene", "chaos": 5}
    assert [outcome(n, scene, "1d10")["answer"] for n in (4, 5, 6)] == ["Interrupted", "Altered", "As expected"]
    table = {"kind": "table", "entries": ["Rain", "Drought"]}
    assert outcome(2, table, "1d2")["answer"] == "Drought"
    for data in (dict(QUESTION, chaos=True), dict(QUESTION, chance=0), dict(QUESTION, prompt=" "),
                 dict(QUESTION, answer="Yes"), dict(table, entries=["a"]), dict(table, entries=["a", " "])):
        with pytest.raises(ValidationError):
            command(data)
    for data in (QUESTION, scene, table):
        with pytest.raises(RPGValidationError):
            outcome(2, data, "1d6+1")


def test_oracle_is_replayable_persistent_and_private():
    service = RPGService(repo=RPGRepository.initialized(CharactersRAGDB(":memory:", "oracle")), owner_user_id=1)
    cid = service.create_campaign("Sea", None, "fate", "campaign").id
    sid = service.create_session(cid, "Port", "fate", "session").id
    shared = PartyService(service)
    shared.grant(sid, 2, "spectator", [], shared.roster(sid)["version"], "watch")
    first = service.resolve_roll(sid, command(QUESTION), "user", "ask", roller=DiceRoller(injected_values=[33]))
    assert first == service.resolve_roll(sid, command(QUESTION), "user", "ask", roller=DiceRoller(injected_values=[90]))
    with pytest.raises(RPGConflictError):
        service.resolve_roll(sid, command(dict(QUESTION, chaos=9)), "user", "ask")
    snapshot = service.get_snapshot(sid).snapshot
    assert len(snapshot.rolls) == 1
    assert snapshot.rolls[0]["result"]["answer"] == "Yes · Twist"
    assert snapshot.rolls[0]["result"]["oracle"] == QUESTION
    assert service.rebuild_snapshot(sid, idempotency_key="rebuild").snapshot.snapshot_json == asdict(snapshot)
    assert "rusted" not in json.dumps(shared.view(sid, 2))
    child = service.create_session(cid, "Day two", "fate", "next",
                                   continue_from=(sid, service.get_snapshot(sid).snapshot_version)).id
    assert not service.get_snapshot(child).snapshot.rolls
