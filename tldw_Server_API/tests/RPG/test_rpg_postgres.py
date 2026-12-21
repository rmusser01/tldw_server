"""Exercise multiplayer across real ChaCha PostgreSQL checkouts."""

import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier
from typing import Any

import pytest

from tldw_Server_API.app.core.Character_Chat.character_conversation_factory import create_character_conversation
from tldw_Server_API.app.core.DB_Management.backends.base import DatabaseBackend, DatabaseError
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import BackendConnectionWrapper, CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.RPG_DB import RPGRepository
from tldw_Server_API.app.core.RPG.dice import DiceRoller
from tldw_Server_API.app.core.RPG.errors import RPGConflictError, RPGNotFoundError
from tldw_Server_API.app.core.RPG.mechanics import RollRequest
from tldw_Server_API.app.core.RPG.models import DiceRollResult
from tldw_Server_API.app.core.RPG.party import PartyService
from tldw_Server_API.app.core.RPG.service import RPGService

pytestmark = pytest.mark.integration


def test_postgres_party_actions_and_continuation(
    pg_restricted_backend: DatabaseBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reopen a shared map and check receipts, private ownership and continuation."""
    # The user's local model inventory is independent of the stored RPG link.
    monkeypatch.setattr(
        "tldw_Server_API.app.core.Chat.chat_service.known_models_for_provider_cached", lambda provider: ("local-test",)
    )
    db = CharactersRAGDB(":memory:", "1", backend=pg_restricted_backend, owner_user_id="1")
    try:
        repo = RPGRepository.initialized(db)
        gm = RPGService(repo=repo, owner_user_id=1)
        campaign = gm.create_campaign("Coast", None, "fate", "c")
        sid = gm.create_session(campaign.id, "Fog", "fate", "s").id
        gm.record_events(
            sid,
            [
                {"event_type": "actor.upserted", "event_payload": {"actor_id": "a", "name": "Ari"}},
                {
                    "event_type": "board.set",
                    "event_payload": {
                        "board_id": "pier",
                        "name": "Pier",
                        "width": 3,
                        "height": 3,
                        "terrain": ["..."] * 3,
                        "tokens": [{"actor_id": "a", "label": "Ari", "x": 0, "y": 0, "hidden": False}],
                    },
                },
            ],
            "user",
            0,
            "seed",
        )
        party = PartyService(gm)
        party.grant(sid, 2, "player", ["a"], campaign.version, "invite")
        assert party.action(sid, 2, "a", "Row east", 2, "row") == {"sequence_number": 3}
        assert party.action(sid, 2, "a", "Row east", 2, "row") == {"sequence_number": 3}
        with pytest.raises(RPGConflictError):
            party.move(sid, 2, "pier", "a", 1, 0, 2, "stale")
        assert party.move(sid, 2, "pier", "a", 1, 0, 3, "east") == {"sequence_number": 4}
        db.close_connection()
        assert repo._schema_present()
        assert party.view(sid, 2)["board"]["tokens"][0]["x"] == 1
        assert gm.get_campaign_detail(campaign.id)[1] == 1
        assert gm.list_campaigns()[1] == gm.list_sessions()[1] == 1
        assert RPGService(repo=repo, owner_user_id=2).list_campaigns()[1] == 0
        session, pending = gm.get_session_detail(sid)
        assert pending == 0
        card = db.add_character_card({"name": "Marin", "description": "The GM"})
        chat_id = create_character_conversation(
            db,
            conversation_data={"character_id": card, "client_id": "1", "title": "GM"},
            provider="local-llm",
            model="local-test",
            initial_messages=[
                {"id": "start", "sender": "user", "content": "Row east."},
                {"id": "intro", "sender": "assistant", "content": "A bell rings.", "parent_message_id": "start"},
            ],
        )
        state = db.conversation_resume_store.get_roleplay_resume_state(chat_id, owner_client_id="1")
        assert state["resume_eligible"], state["resume_ineligible_reason"]
        gm.update_session(
            sid, expected_version=session.version, change_chat=True, linked_chat_id=chat_id, idempotency_key="link"
        )
        assert gm.get_session_detail(sid)[0].linked_chat_id == chat_id
        gm.record_events(
            sid, [{"event_type": "quest.upserted", "event_payload": {"quest_id": "bell"}}], "model", 4, "quest"
        )
        assert gm.list_proposals(sid)[1] == gm.get_session_detail(sid)[1] == 1
        second = gm.create_session(
            campaign.id, "Dawn", "fate", "next", continue_from=(sid, session.current_snapshot_version)
        )
        assert gm.get_snapshot(second.id).snapshot.board["tokens"][0]["x"] == 1
        rebuilt = gm.rebuild_snapshot(second.id, idempotency_key="repair")
        assert rebuilt.snapshot.snapshot_json["board"]["tokens"][0]["x"] == 1
        assert rebuilt.snapshot.snapshot_json["actors"]["a"]["name"] == "Ari"
        assert rebuilt.snapshot.last_event_sequence == 0
        assert gm.rebuild_snapshot(second.id, idempotency_key="repair").replayed
        with pytest.raises(RPGNotFoundError):
            party.view(second.id, 2)
        # Record a linked checkpoint and unlink it before branching.
        gm.resolve_roll(
            sid, RollRequest(expression="1d6", expected_last_event_sequence=4), "user", "branch-roll",
            roller=DiceRoller(injected_values=[5]),
        )
        linked = gm.get_snapshot(sid)
        from tldw_Server_API.app.core.RPG import service as service_module

        def unlink_during_rebuild() -> None:
            with _owner(pg_restricted_backend) as other:
                other.update_session(
                    sid, expected_version=other.get_session_detail(sid)[0].version, change_chat=True,
                    linked_chat_id=None, idempotency_key="unlink",
                )

        reduce = service_module.reduce_events

        def interleave(state: Any, events: Any, *, replay: bool = False) -> Any:
            assert replay, "snapshot rebuild must replay historical events"
            with ThreadPoolExecutor(max_workers=1) as worker:
                worker.submit(unlink_during_rebuild).result(timeout=60)
            return reduce(state, events, replay=replay)

        with monkeypatch.context() as patch:
            patch.setattr(service_module, "reduce_events", interleave)
            with pytest.raises(RPGConflictError, match="stale_session_cursor"):
                gm.rebuild_snapshot(sid, idempotency_key="rebuild-linked")
        assert gm.get_snapshot(sid).snapshot_version == linked.snapshot_version
        retry = gm.rebuild_snapshot(sid, idempotency_key="rebuild-linked")
        assert retry.snapshot.diagnostics_json["linked_chat_id_at_checkpoint"] is None
        gm.resolve_roll(
            sid, RollRequest(expression="1d6", expected_last_event_sequence=5), "user", "other-roll"
        )
        fork = gm.create_session(
            campaign.id, "Other path", session.adapter_key, "branch", branch_from=(sid, linked.snapshot_version)
        )
        restored = gm.get_snapshot(fork.id)
        assert restored.diagnostics["branched_from"]["linked_chat_id_at_checkpoint"] == chat_id
        assert restored.diagnostics["branched_from"]["linked_chat_id_at_branch"] is None
        assert fork.linked_chat_id is None and restored.snapshot.rolls == linked.snapshot.rolls
        assert restored.snapshot.table_messages == []
        with pytest.raises(RPGNotFoundError):
            party.view(fork.id, 2)
        party.grant(sid, 2, "revoke", [], party.roster(sid)["version"], "revoke")
        with pytest.raises(RPGNotFoundError):
            party.view(sid, 2)
    finally:
        db.close_connection()
        db.close_all_connections()


@contextmanager
def _owner(backend: DatabaseBackend, uid: int = 1) -> Iterator[RPGService]:
    """Use an independent ChaCha checkout for each participant or worker."""
    db = CharactersRAGDB(":memory:", str(uid), backend=backend, owner_user_id=str(uid))
    try:
        yield RPGService(repo=RPGRepository.initialized(db), owner_user_id=uid)
    finally:
        db.close_connection()
        db.close_all_connections()


def test_revocation_during_party_poll(pg_restricted_backend: DatabaseBackend, monkeypatch: pytest.MonkeyPatch) -> None:
    """A poll racing a revocation must never include later messages."""
    with _owner(pg_restricted_backend) as gm, ThreadPoolExecutor(max_workers=1) as worker:
        campaign = gm.create_campaign("Coast", None, "fate", "c")
        sid = gm.create_session(campaign.id, "Fog", "fate", "s").id
        party = PartyService(gm)
        party.grant(sid, 2, "spectator", [], campaign.version, "invite")

        def revoke_and_post() -> None:
            with _owner(pg_restricted_backend) as writer:
                host = PartyService(writer)
                host.grant(sid, 2, "revoke", [], host.roster(sid)["version"], "revoke")
                event = {"event_type": "table.message", "event_payload": {
                    "message_id": "private", "actor_id": "GM", "text": "After revocation",
                }}
                writer.record_events(sid, [event], "user", 0, "later")

        execute = BackendConnectionWrapper.execute
        revoked = False

        def interleave(conn: BackendConnectionWrapper, query: str, *args: Any, **kwargs: Any) -> Any:
            """Pause the reader once the statement containing membership has executed."""
            nonlocal revoked
            result = execute(conn, query, *args, **kwargs)
            if not revoked and "rpg_campaigns" in query.lower():
                revoked = True
                worker.submit(revoke_and_post).result(timeout=30)
            return result

        monkeypatch.setattr(BackendConnectionWrapper, "execute", interleave)
        view = party.view(sid, 2)
        assert revoked
        assert view["messages"] == []
        assert gm.get_snapshot(sid).last_event_sequence == 1
        with pytest.raises(RPGNotFoundError):
            party.view(sid, 2)


@pytest.mark.parametrize("source", ["user", "mcp"])
def test_concurrent_roll_retries(pg_restricted_backend: DatabaseBackend, source: str) -> None:
    """Two simultaneous commands on separate checkouts must share one draw and receipt."""
    with _owner(pg_restricted_backend) as gm:
        campaign = gm.create_campaign("Coast", None, "fate", "c")
        sid = gm.create_session(campaign.id, "Fog", "fate", "s").id
        command = RollRequest(expression="1d6", expected_last_event_sequence=0)
        start = Barrier(2, timeout=60)
        draws: list[str] = []

        pids = [0, 0]

        def submit(index: int) -> dict[str, Any]:
            """Start each command on a known PostgreSQL connection."""
            with _owner(pg_restricted_backend) as worker, worker.repo.db.transaction() as conn:
                pids[index] = conn.execute("SELECT pg_backend_pid() AS pid").fetchone()["pid"]
                start.wait()

                class CountingRoller(DiceRoller):
                    def roll(self, expression: str) -> DiceRollResult:
                        """Require an actual overlapping retry before the first roll can commit."""
                        draws.append(expression)
                        deadline = time.monotonic() + 10
                        while time.monotonic() < deadline:
                            blocked = conn.execute(
                                "SELECT pg_backend_pid() = ANY(pg_blocking_pids(?)) AS waiting",
                                (pids[1 - index],),
                            ).fetchone()
                            if blocked["waiting"]:
                                return super().roll(expression)
                            time.sleep(0.01)
                        pytest.fail("Retry did not wait for the in-flight roll")

                return worker.resolve_roll(sid, command, source, "once", roller=CountingRoller(injected_values=[3]))

        with ThreadPoolExecutor(max_workers=2) as workers:
            first, second = [workers.submit(submit, i) for i in range(2)]
            assert first.result() == second.result()
        assert draws == ["1d6"]
        session, pending = gm.get_session_detail(sid)
        assert (session.last_event_sequence, pending) == ((1, 0) if source == "user" else (0, 1))
        with pytest.raises(RPGConflictError):
            gm.resolve_roll(sid, command.model_copy(update={"expression": "1d4"}), source, "once")


def test_postgres_tenant_policies(pg_restricted_backend: DatabaseBackend) -> None:
    """The database itself must isolate owners even with incorrect repository arguments."""
    with _owner(pg_restricted_backend, 1) as host, _owner(pg_restricted_backend, 2) as guest:
        campaign = host.create_campaign("Coast", None, "fate", "campaign")
        sid = host.create_session(campaign.id, "Pier", "fate", "session").id
        party = PartyService(host)
        party.grant(sid, 2, "spectator", [], campaign.version, "grant")
        assert party.view(sid, 2)["role"] == "spectator"
        own = guest.create_campaign("Forest", None, "fate", "campaign")
        assert guest.repo.get_campaign(2, own.id).title == "Forest"
        with pytest.raises(RPGNotFoundError):
            guest.repo.get_campaign(1, campaign.id)
        with pytest.raises(RPGNotFoundError):
            guest.repo.get_latest_snapshot(1, sid)
        with pytest.raises(RPGNotFoundError):
            PartyService(RPGService(repo=guest.repo, owner_user_id=1)).view(sid, 2)
        with pytest.raises(DatabaseError):
            RPGService(repo=guest.repo, owner_user_id=1).create_campaign("Wrong owner", None, "fate", "bad")

        # Simulate a deployment with the original tables but incomplete policies.
        with host.repo.db.transaction() as conn:
            conn.execute("ALTER TABLE rpg_sessions NO FORCE ROW LEVEL SECURITY")
            conn.execute("DROP POLICY rpg_tenant ON rpg_campaigns")
            conn.execute("ALTER POLICY rpg_tenant ON rpg_session_events USING (true)")
        assert not host.repo._schema_present()
        repaired = RPGRepository.initialized(host.repo.db)
        assert repaired._schema_present()
        assert repaired.get_session(1, sid).campaign_id == campaign.id
        with pytest.raises(RPGNotFoundError):
            guest.repo.get_session(1, sid)
