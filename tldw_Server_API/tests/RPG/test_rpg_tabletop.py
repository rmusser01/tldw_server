"""Shared board visibility, competing moves and replay."""

import json
from dataclasses import asdict

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGNotFoundError, RPGValidationError
from tldw_Server_API.app.core.RPG.party import PartyService
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit


@pytest.fixture
def board():
    gm = RPGService(repo=RPGRepository.initialized(CharactersRAGDB(":memory:", "board")), owner_user_id=1)
    cid = gm.create_campaign("Harbor", None, "fate", "c").id
    sid = gm.create_session(cid, "Reef", "fate", "s").id
    gm.record_events(sid, [
        {"event_type": "actor.upserted", "event_payload": {"actor_id": key, "name": key}}
        for key in ("pilot", "guide", "ghost")
    ], "user", 0, "actors")
    party = PartyService(gm)
    party.grant(sid, 2, "player", ["pilot", "ghost"], party.roster(sid)["version"], "p")
    party.grant(sid, 3, "spectator", [], party.roster(sid)["version"], "s")
    scene = {"board_id": "bay", "name": "Salt flats", "width": 4, "height": 3,
             "terrain": ["....", "~~.#", "^^.."], "tokens": [
        {"actor_id": key, "label": key.upper(), "x": index, "y": 1, "hidden": key == "ghost"}
        for index, key in enumerate(("pilot", "guide", "ghost"))
    ]}
    return gm, party, sid, scene


def test_board_reconnect_visibility_and_turn_order(board):
    gm, party, sid, scene = board
    gm.record_events(sid, [{"event_type": "board.set", "event_payload": scene},
                           {"event_type": "encounter.started",
                            "event_payload": {"encounter_id": "reef", "order": ["guide", "pilot"]}}],
                     "user", 3, "start")
    assert "ghost" not in json.dumps(party.view(sid, 3)).lower()
    assert party.view(sid, 3)["current"] == "guide"
    assert party.view(sid, 3)["actors"]["guide"]["name"] == "GUIDE"
    assert "GHOST" not in json.dumps(party.view(sid, 2))
    for uid, actor in [(2, "pilot"), (2, "ghost"), (2, "guide"), (3, "pilot")]:
        with pytest.raises(RPGNotFoundError):
            party.move(sid, uid, "bay", actor, 1, 1, 5, "bad")
    gm.record_events(sid, [{"event_type": "encounter.advanced", "event_payload": {"encounter_id": "reef"}}],
                     "user", 5, "next")
    receipt = party.move(sid, 2, "bay", "pilot", 3, 1, 6, "one")
    assert party.move(sid, 2, "bay", "pilot", 3, 1, 6, "one") == receipt
    with pytest.raises(RPGConflictError):
        party.move(sid, 2, "bay", "pilot", 2, 1, 6, "competing")
    fresh = PartyService(gm).view(sid, 3)
    assert fresh["board"]["tokens"][0]["x"] == 3
    assert fresh["last_event_sequence"] == 7 and len(fresh["board"]["tokens"]) == 2
    final = gm.get_snapshot(sid)
    assert len(final.snapshot.board["tokens"]) == 3
    assert gm.rebuild_snapshot(sid, idempotency_key="repair").snapshot.snapshot_json == asdict(final.snapshot)
    party.grant(sid, 2, "revoke", [], party.roster(sid)["version"], "remove")
    with pytest.raises(RPGNotFoundError):
        party.move(sid, 2, "bay", "pilot", 3, 1, 6, "one")


def test_board_constraints_and_continuation(board):
    gm, _, sid, scene = board
    token = scene["tokens"][0]
    for bad in ({"width": 22}, {"terrain": ["."]}, {"name": ""}, {"tokens": [token, token]},
                {"tokens": [token | {"x": -1}]}, {"tokens": [token | {"hidden": 0}]},
                {"tokens": [token | {"actor_id": "none"}]}, {"secret": "unexpected"}):
        with pytest.raises(RPGValidationError):
            gm.record_events(sid, [{"event_type": "board.set", "event_payload": scene | bad}], "user", 3, "invalid")
    gm.record_events(sid, [{"event_type": "board.set", "event_payload": scene}], "user", 3, "board")
    for bad in ({"x": True}, {"y": 3}, {"board_id": "elsewhere"}, {"actor_id": "absent"}, {"hidden": False}):
        event = {"event_type": "board.moved",
                 "event_payload": {"board_id": "bay", "actor_id": "pilot", "x": 0, "y": 1} | bad}
        with pytest.raises(RPGValidationError):
            gm.record_events(sid, [event], "user", 4, "invalid")
    session = gm.repo.get_session(1, sid)
    next_session = gm.create_session(session.campaign_id, "Sea", "fate", "next",
                                     continue_from=(sid, session.current_snapshot_version))
    assert gm.get_snapshot(next_session.id).snapshot.board == scene


@pytest.mark.parametrize("archive", ["campaign", "session"])
def test_archived_tables_replay_but_refuse_new_events(board, archive: str) -> None:
    """Archiving does not move the cursor, so an open host tab still has the old sequence."""
    gm, _, sid, scene = board
    event = {"event_type": "board.set", "event_payload": scene}
    receipt = gm.record_events(sid, [event], "user", 3, "board")
    session = gm.repo.get_session(1, sid)
    if archive == "session":
        gm.update_session(sid, status="archived", expected_version=session.version, idempotency_key="archive")
    else:
        campaign = gm.repo.get_campaign(1, session.campaign_id)
        gm.update_campaign(campaign.id, status="archived", expected_version=campaign.version, idempotency_key="archive")
    replay = gm.record_events(sid, [event], "user", 3, "board")
    assert replay.committed_events == receipt.committed_events
    message = {"event_type": "table.message", "event_payload": {"message_id": "1", "actor_id": "GM", "text": "Hi"}}
    with pytest.raises(RPGConflictError, match="inactive_session"):
        gm.record_events(sid, [message], "user", 4, "later")
    with pytest.raises(RPGConflictError, match="inactive_session"):
        gm.record_events(sid, [event], "user", 4, "edit")
    with pytest.raises(RPGConflictError, match="inactive_session"):
        gm.record_events(sid, [{"event_type": "quest.upserted", "event_payload": {"quest_id": "quest"}}],
                         "model", 4, "proposal")
    assert gm.repo.get_session(1, sid).last_event_sequence == 4


def test_move_retry_survives_turn_change_but_not_revocation(board) -> None:
    """A lost acknowledgement must not turn a completed move into a new move."""
    gm, party, sid, scene = board
    gm.record_events(sid, [
        {"event_type": "board.set", "event_payload": scene},
        {"event_type": "encounter.started", "event_payload": {"encounter_id": "reef", "order": ["pilot", "guide"]}},
    ], "user", 3, "start")
    receipt = party.move(sid, 2, "bay", "pilot", 3, 1, 5, "move")
    gm.record_events(sid, [{"event_type": "encounter.advanced", "event_payload": {"encounter_id": "reef"}}],
                     "user", 6, "next")
    assert party.view(sid, 2)["current"] == "guide"
    assert party.move(sid, 2, "bay", "pilot", 3, 1, 5, "move") == receipt
    with pytest.raises(RPGConflictError):
        party.move(sid, 2, "bay", "pilot", 2, 1, 5, "move")
    with pytest.raises(RPGNotFoundError):
        party.move(sid, 2, "bay", "pilot", 2, 1, 7, "other")
    assert gm.repo.get_session(1, sid).last_event_sequence == 7
    party.grant(sid, 2, "revoke", [], party.roster(sid)["version"], "remove")
    with pytest.raises(RPGNotFoundError):
        party.move(sid, 2, "bay", "pilot", 3, 1, 5, "move")
