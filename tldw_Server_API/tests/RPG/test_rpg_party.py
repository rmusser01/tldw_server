"""Shared views and turns enforce separate player, spectator and owner authority."""

import json

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGNotFoundError, RPGValidationError
from tldw_Server_API.app.core.RPG.party import PartyService
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit


@pytest.fixture
def party():
    repo = RPGRepository.initialized(CharactersRAGDB(":memory:", "party"))
    gm = RPGService(repo=repo, owner_user_id=1)
    cid = gm.create_campaign("Private GM campaign", None, "fate", "c").id
    sid = gm.create_session(cid, "Private GM notes", "fate", "s").id
    gm.record_events(sid, [
        {"event_type": "actor.upserted", "event_payload": {"actor_id": "a", "name": "Ari", "secret": "GM vault"}},
        {"event_type": "actor.upserted", "event_payload": {"actor_id": "b", "name": "GM villain"}},
        {"event_type": "note.added", "event_payload": {"note_id": "n", "text": "GM vault"}},
    ], "user", 0, "seed")
    gm.record_events(sid, [{"event_type": "quest.upserted", "event_payload": {"quest_id": "GM quest"}}],
                     "model", 3, "pending")
    shared = PartyService(gm)
    shared.grant(sid, 2, "player", ["a"], shared.roster(sid)["version"], "player")
    shared.grant(sid, 3, "spectator", [], shared.roster(sid)["version"], "watch")
    return gm, sid, shared


def test_invalid_stored_membership_denies_shared_view(party) -> None:
    """A non-object entry in a stored grant is not a party membership."""
    gm, sid, shared = party
    session = gm.repo.get_session(gm.owner_user_id, sid)
    campaign = gm.repo.get_campaign(gm.owner_user_id, session.campaign_id)
    campaign.settings["party"][str(sid)]["2"] = "player"
    with gm.repo.db.transaction() as conn:
        conn.execute(
            "UPDATE rpg_campaigns SET settings_json = ? WHERE id = ? AND owner_user_id = ?",
            (json.dumps(campaign.settings), campaign.id, gm.owner_user_id),
        )

    with pytest.raises(RPGNotFoundError, match="shared_session_unavailable"):
        shared.view(sid, 2)


def test_party_rights_projection_and_revocation(party):
    gm, sid, shared = party
    with pytest.raises(RPGNotFoundError):
        shared.view(sid, 4)
    player = shared.view(sid, 2)
    assert player["actors"] == {"a": {"name": "Ari"}}
    assert "GM" not in json.dumps(player)
    assert player["actor_ids"] == ["a"]
    assert shared.view(sid, 3)["actor_ids"] == []
    for uid, actor in ((2, "b"), (3, "a"), (2, "GM")):
        with pytest.raises(RPGNotFoundError):
            shared.action(sid, uid, actor, "no", 3, "no")
    shared.action(sid, 2, "a", "Find the boat", 3, "message")
    shared.action(sid, 2, "a", "Find the boat", 3, "message")
    assert len(shared.view(sid, 3)["messages"]) == 1
    assert shared.view(sid, 3)["actors"] == {"a": {"name": "Ari"}}
    with pytest.raises(RPGConflictError):
        shared.action(sid, 2, "a", "Other turn", 3, "other")
    assert gm.list_events(sid)[-1].source_actor_id == "user:2"
    foreign = RPGService(repo=gm.repo, owner_user_id=2)
    for read in (foreign.get_snapshot, foreign.list_events, foreign.list_proposals, foreign.list_session_rules_pack_refs):
        with pytest.raises(RPGNotFoundError):
            read(sid)
    version = shared.roster(sid)["version"]
    shared.grant(sid, 2, "revoke", [], version, "revoke")
    with pytest.raises(RPGNotFoundError):
        shared.action(sid, 2, "a", "Find the boat", 3, "message")
    with pytest.raises(RPGNotFoundError):
        shared.view(sid, 2)


def test_session_membership_cannot_cross_continuation(party):
    gm, sid, shared = party
    source = gm.repo.get_session(1, sid)
    next_id = gm.create_session(source.campaign_id, "Later", "fate", "next",
                                continue_from=(sid, source.current_snapshot_version)).id
    with pytest.raises(RPGNotFoundError):
        shared.view(next_id, 2)
    with pytest.raises(RPGValidationError):
        shared.grant(sid, 5, "player", ["missing"], shared.roster(sid)["version"], "bad")
    with pytest.raises(RPGConflictError):
        shared.grant(sid, 5, "spectator", [], 1, "stale")


def test_two_players_can_only_win_one_cursor(tmp_path):
    """Two independent database connections race on the same observed session cursor."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    path = str(tmp_path / "party-race.db")

    def session_service():
        return RPGService(repo=RPGRepository.initialized(CharactersRAGDB(path, "owner")), owner_user_id=1)

    gm = session_service()
    campaign = gm.create_campaign("Tide", None, "fate", "c")
    sid = gm.create_session(campaign.id, "Beach", "fate", "s").id
    gm.record_events(sid, [
        {"event_type": "actor.upserted", "event_payload": {"actor_id": str(uid)}} for uid in (2, 3)
    ], "user", 0, "party")
    party = PartyService(gm)
    for uid in (2, 3):
        party.grant(sid, uid, "player", [str(uid)], party.roster(sid)["version"], f"invite-{uid}")
    start = Barrier(2)

    def post(uid):
        service = session_service()
        try:
            start.wait(timeout=30)
            PartyService(service).action(sid, uid, str(uid), "My turn", 2, "same-client-key")
            return "recorded"
        except RPGConflictError:
            return "stale"
        finally:
            service.repo.db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as players:
        assert sorted(players.map(post, [2, 3])) == ["recorded", "stale"]
    assert len(party.view(sid, 2)["messages"]) == 1
    gm.repo.db.close_connection()


def test_private_journal_is_never_projected_to_invited_accounts(party):
    """A continued world entry is owner-only even while playing in shared mode."""
    gm, sid, shared = party
    entry = {"entry_id": "debt", "text": "Secret creditor", "kind": "Promise", "resolved": False}
    gm.record_events(sid, [{"event_type": "journal.upserted", "event_payload": entry}], "user", 3, "journal")
    for guest in (2, 3):
        view = shared.view(sid, guest)
        assert "journal" not in view and "Secret creditor" not in json.dumps(view)


def test_undiscovered_schedule_and_contact_notes_are_absent_from_shared_views(party):
    """Neither role inherits the owner's raw campaign state."""
    gm, sid, shared = party
    gm.record_events(
        sid,
        [
            {
                "event_type": "npc.upserted",
                "event_payload": {"npc_id": "npc", "name": "Jun", "gm_motivation": "Hidden plot"},
            },
            {
                "event_type": "calendar.scheduled",
                "event_payload": {"schedule_id": "ambush", "title": "Hidden plot", "day": 3, "known": False},
            },
        ],
        "user",
        3,
        "private",
    )
    assert "Hidden plot" not in gm.draft_recap(sid, 4, 5)["text"]
    for guest in (2, 3):
        view = shared.view(sid, guest)
        assert "calendar" not in view and "npcs" not in view and "Hidden plot" not in json.dumps(view)


def test_retrieve_only_disclosed_adventure_sections_on_each_read(party):
    """Role changes affect retries even when the session cursor is unchanged."""
    from tldw_Server_API.app.core.RPG.context import SessionContextBuilder

    gm, sid, shared = party
    sections = {
        f"77199-{i}": {
            "media_id": 77199,
            "revision": "SECRET EDITION",
            "line": i + 1,
            "index": i,
            "kind": "npc",
            "visibility": role,
            "text": text,
        }
        for i, (role, text) in enumerate(
            [("private", "traitor"), ("hidden", "ambush"), ("players", "whisper"), ("table", "ferry")]
        )
    }
    gm.record_events(
        sid,
        [{"event_type": "adventure.published", "event_payload": {"source_id": "77199", "sections": sections}}],
        "user",
        3,
        "doc",
        internal_command="adventure.published",
    )

    def read():
        return shared.view(sid, 2).get("adventure", [])

    def prompt():
        return SessionContextBuilder(5000).build("fate", "Dock", gm.get_snapshot(sid).snapshot, []).text

    assert [s["text"] for s in read()] == ["whisper", "ferry"]
    for secret in ("77199", "SECRET EDITION", "traitor", "ambush"):
        assert secret not in json.dumps(read()) and secret not in prompt()
    assert "whisper" not in prompt() and "ferry" in prompt()
    assert [s["text"] for s in shared.view(sid, 3)["adventure"]] == ["ferry"]
    shared.grant(sid, 2, "spectator", [], shared.roster(sid)["version"], "demote")
    assert [s["text"] for s in read()] == ["ferry"]
    reveal = {"event_type": "adventure.visibility", "event_payload": {"section_id": "77199-1", "visibility": "table"}}
    for _ in range(2):
        gm.record_events(sid, [reveal], "user", 4, "show")
    assert "ambush" in prompt()
    assert [s["text"] for s in read()] == ["ambush", "ferry"]
    shared.grant(sid, 2, "revoke", [], shared.roster(sid)["version"], "remove")
    with pytest.raises(RPGNotFoundError):
        read()


def test_waypoints_require_discovery_and_explicit_sharing(party):
    gm, sid, shared = party

    def send(action, **payload):
        seq = gm.get_session_detail(sid)[0].last_event_sequence
        gm.record_events(
            sid,
            [{"event_type": "atlas." + action, "event_payload": {"atlas_id": "isles", **payload}}],
            "user",
            seq,
            "atlas" + str(seq),
        )

    send("set", terrain=[".~", "##"])
    send("marked", x=1, y=0, label="Pier", note="Ferry", public=True)
    send("marked", x=0, y=0, label="Trap", note="Thieves", public=False)
    assert shared.view(sid, 2)["atlas"]["marks"] == {}
    send("travel", route=[{"x": 1, "y": 0}])
    view = shared.view(sid, 3)["atlas"]
    assert view["terrain"] == [".~", "??"] and view["cost"] == 3
    assert "Ferry" in json.dumps(view) and "Thieves" not in json.dumps(view)
    assert len(gm.get_snapshot(sid).snapshot.atlas["marks"]) == 2
