"""Only GM-approved, in-scope NPC intentions can affect committed play."""

from dataclasses import asdict

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGValidationError
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.unit

profile = {
    "npc_id": "n",
    "goal": "Watch the gate",
    "voice": "Soft",
    "memory": "Sealed letter",
    "actions": ["speak", "wait"],
    "max_tokens": 96,
}
intent = {"npc_id": "n", "action": "speak", "text": "Welcome"}


def event(kind, data):
    return {"event_type": "npc." + kind, "event_payload": data}


@pytest.fixture
def game():
    gm = RPGService(repo=RPGRepository.initialized(CharactersRAGDB(":memory:", "npc")), owner_user_id=4)
    campaign = gm.create_campaign("City", None, "fate", "c")
    session = gm.create_session(campaign.id, "Harbor", "fate", "s")
    gm.replace_authority_settings(
        session.id,
        expected_version=session.version,
        idempotency_key="auto",
        authority_settings={
            "model_auto_commit": True,
            "model_auto_commit_event_types": ["npc.intent"],
            "import_auto_commit": True,
            "mcp_auto_commit": True,
        },
    )
    gm.record_events(
        session.id,
        [
            event("upserted", {"npc_id": "n", "name": "Reed"}),
            event("upserted", {"npc_id": "h", "name": "Hidden", "discovered": False}),
            event("configured", profile),
        ],
        "user",
        0,
        "setup",
    )
    return gm, session.id


async def test_explicit_review_even_with_auto_commit_and_continuation(game):
    gm, sid = game

    def propose():
        return gm.record_events(sid, [event("intent", intent)], "user", 3, "decide").proposal

    pending = propose()
    assert pending and propose().id == pending.id
    assert gm.repo.get_proposal(owner_user_id=4, proposal_id=pending.id).source_type == "model"
    assert "last_intent" not in gm.get_snapshot(sid).snapshot.npc_profiles["n"]
    for _ in range(2):
        gm.apply_proposal(sid, pending.id, 3, "ok")
    gm.record_events(sid, [event("configured", dict(profile, voice="Loud"))], "user", 4, "edit")
    state = gm.get_snapshot(sid).snapshot
    assert state.npc_profiles["n"]["voice"] == "Loud"
    assert state.npc_profiles["n"]["last_intent"] == {"action": "speak", "text": "Welcome"}
    assert state.for_continuation().npc_profiles == state.npc_profiles
    gm.rebuild_snapshot(sid, idempotency_key="verify")
    assert asdict(gm.get_snapshot(sid).snapshot) == asdict(state)
    context = await gm.build_context(sid, max_chars=2000)
    assert "Welcome" in context.text and "Sealed letter" not in context.text
    assert "Hidden" not in context.text


def test_no_mixed_writes_or_foreign_actions(game):
    gm, sid = game
    for edits in (
        {"npc_id": "h"},
        {"npc_id": "missing"},
        {"action": "act"},
        {"target": "x"},
        {"text": " "},
        {"text": "x" * 501},
    ):
        with pytest.raises(RPGValidationError):
            gm.record_events(sid, [event("intent", {**intent, **edits})], "user", 3, "bad")
    with pytest.raises(RPGValidationError):
        gm.record_events(sid, [event("configured", profile), event("intent", intent)], "user", 3, "batch")
    for edits in (
        {"npc_id": "h"},
        {"actions": []},
        {"actions": ["wait", "wait"]},
        {"max_tokens": 513},
        {"memory": "x" * 701},
        {"last_intent": intent},
    ):
        with pytest.raises(RPGValidationError):
            gm.record_events(sid, [event("configured", {**profile, **edits})], "user", 3, "bad")
    for source in ("model", "mcp", "import"):
        with pytest.raises(RPGValidationError):
            gm.record_events(sid, [event("configured", profile)], source, 3, "bad")
    assert gm.get_snapshot(sid).last_event_sequence == 3


def test_changed_knowledge_invalidates_a_pending_decision(game):
    gm, sid = game
    pending = gm.record_events(sid, [event("intent", intent)], "user", 3, "decision").proposal
    gm.record_events(sid, [event("configured", dict(profile, actions=["wait"]))], "user", 3, "change")
    with pytest.raises(RPGConflictError):
        gm.apply_proposal(sid, pending.id, 3, "late")
    assert "last_intent" not in gm.get_snapshot(sid).snapshot.npc_profiles["n"]
