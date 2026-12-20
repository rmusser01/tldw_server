"""Authoritative action resolution on an existing board and encounter."""

from dataclasses import asdict

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.combat import CombatAction
from tldw_Server_API.app.core.RPG.dice import DiceRoller
from tldw_Server_API.app.core.RPG.errors import RPGValidationError
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit


def game(system="pf2e", distance=2):
    repo = RPGRepository.initialized(CharactersRAGDB(":memory:", "tactics"))
    gm = RPGService(repo=repo, owner_user_id=42)
    adapter = "fate" if system == "custom" else system
    cid = gm.create_campaign("Fog", None, adapter, "c").id
    if system == "custom":
        definition = {"name": "Lake", "version": 1, "dice": "1d20", "attributes": ["dex"], "comparison": "at_least"}
        gm.update_campaign(cid, expected_version=1, change_rules=True, custom_rules=definition, idempotency_key="rules")
    sid = gm.create_session(cid, "The ridge", adapter, "s").id
    attrs = dict.fromkeys(["str", "dex", "con", "int", "wis", "cha"], 10 if system == "dnd5e_srd" else 1)
    pool = "fate_points" if system == "fate" else "hp"
    if system == "custom":
        pool = "points"
        attrs = {"dex": 1}
    sheet = {
        "system": system,
        "level": 1,
        "attributes": attrs,
        "abilities": [],
        "resources": {pool: {"maximum": 2, "current": 2}, "ammo": {"maximum": 1, "current": 1}},
    }
    order = ["enemy", "hero"]
    gm.record_events(
        sid,
        [
            *[
                {"event_type": "actor.upserted", "event_payload": {"actor_id": k, "name": k, "sheet": sheet}}
                for k in order
            ],
            {
                "event_type": "board.set",
                "event_payload": {
                    "board_id": "b",
                    "name": "Hall",
                    "width": 6,
                    "height": 3,
                    "terrain": ["......", ".#....", "......"],
                    "tokens": [
                        {"actor_id": a, "label": a, "hidden": False, "x": x, "y": 0}
                        for a, x in zip(order, [0, distance])
                    ],
                },
            },
            {"event_type": "encounter.started", "event_payload": {"encounter_id": "e", "order": order}},
        ],
        "user",
        0,
        "seed",
    )
    return gm, sid


def command(**kwargs):
    return CombatAction.model_validate(
        {
            "actor_id": "enemy",
            "action": "shot",
            "attribute": "dex",
            "target_id": "hero",
            "expected_last_event_sequence": 4,
            **kwargs,
        }
    )


@pytest.mark.parametrize("system", ["fate", "dnd5e_srd", "pf2e", "custom"])
def test_enemy_attack_once_and_historical_replay(system):
    gm, sid = game(system)
    roller = DiceRoller(injected_values=[17], injected_fate_values=[1] * 4)
    result = gm.resolve_combat(sid, command(), "fire", roller=roller)
    assert gm.resolve_combat(sid, command(), "fire", roller=roller) == result
    state = gm.get_snapshot(sid).snapshot
    assert len(state.rolls) == 1 and state.rolls[0]["result"]["success"]
    assert state.encounter["current"] == "hero"
    assert state.actors["enemy"]["sheet"]["resources"]["ammo"]["current"] == 0
    assert (
        state.actors["hero"]["sheet"]["resources"][
            "points" if system == "custom" else "fate_points" if system == "fate" else "hp"
        ]["current"]
        == 1
    )
    assert gm.rebuild_snapshot(sid, idempotency_key="rebuild").snapshot.snapshot_json == asdict(state)
    with pytest.raises(RPGValidationError):
        gm.record_events(
            sid,
            [{"event_type": "board.moved", "event_payload": {"board_id": "b", "actor_id": "hero", "x": 4, "y": 2}}],
            "user",
            5,
            "bypass",
        )


def test_range_turn_blocked_movement_conditions_and_forgery():
    gm, sid = game(distance=5)
    for invalid in (
        command(),
        command(actor_id="hero", target_id="enemy"),
        command(action="strike"),
        CombatAction(actor_id="enemy", action="move", x=1, y=1, expected_last_event_sequence=4),
    ):
        with pytest.raises(RPGValidationError):
            gm.resolve_combat(sid, invalid, "invalid")
    with pytest.raises(RPGValidationError):
        gm.record_events(
            sid, [{"event_type": "combat.resolved", "event_payload": {"action_id": "forged"}}], "user", 4, "bypass"
        )
    gm.record_events(
        sid,
        [
            {
                "event_type": "encounter.condition",
                "event_payload": {"encounter_id": "e", "actor_id": "enemy", "name": "Stunned", "rounds": 1},
            }
        ],
        "user",
        4,
        "halt",
    )
    with pytest.raises(RPGValidationError, match="incapacitated"):
        gm.resolve_combat(sid, command(expected_last_event_sequence=5), "stunned")


def test_misses_consume_ammo_and_movement_spends_a_turn():
    gm, sid = game()
    gm.resolve_combat(sid, command(), "miss", roller=DiceRoller(injected_values=[1]))
    gm.resolve_combat(
        sid, CombatAction(actor_id="hero", action="move", x=3, y=0, expected_last_event_sequence=5), "walk"
    )
    state = gm.get_snapshot(sid).snapshot
    assert state.encounter["round"] == 2 and state.board["tokens"][1]["x"] == 3
    assert state.actors["hero"]["sheet"]["resources"]["hp"]["current"] == 2
    with pytest.raises(RPGValidationError, match="ammo"):
        gm.resolve_combat(sid, command(expected_last_event_sequence=6), "spent")


@pytest.mark.parametrize("system", ["fate", "dnd5e_srd", "pf2e", "custom"])
def test_attack_uses_equipped_sheet_bonus_once(system):
    """Checks and tactical shots share equipment effects across adapters."""
    gm, sid = game(system)
    item = {"actor_id": "enemy", "item_id": "bow"}
    gm.record_events(sid, [
        {"event_type": "inventory.acquired",
         "event_payload": {**item, "name": "Bow", "quantity": 1, "attribute": "dex", "bonus": 2}},
        {"event_type": "inventory.equipped", "event_payload": {**item, "slot": "hand"}},
    ], "user", 4, "bow")
    roller = DiceRoller(injected_values=[17], injected_fate_values=[1] * 4)
    gm.resolve_combat(sid, command(expected_last_event_sequence=6), "fire", roller=roller)
    roll = gm.get_snapshot(sid).snapshot.rolls[-1]["result"]["roll"]
    assert roll["modifier"] == (2 if system == "dnd5e_srd" else 3)
