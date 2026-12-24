"""Independent SQLite handles exercise VN Play admission and publication boundaries."""

import asyncio
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.VNPlay_DB import VNPlayRepository
from tldw_Server_API.app.core.VN_Play.models import TurnResult
from tldw_Server_API.app.core.VN_Play.service import (
    DeterministicVNPlayTurnAdapter,
    VNPlayConflictError,
    VNPlayService,
)


def _open(path):
    db = CharactersRAGDB(str(path), client_id="vn-lease")
    return VNPlayService(
        repo=VNPlayRepository.initialized(db), owner_user_id=42, adapter=DeterministicVNPlayTurnAdapter()
    )


@pytest.fixture
def players(tmp_path):
    path = tmp_path / "scene.db"
    first = _open(path)
    session = first.create_session(
        mode="freeform",
        title="Rain",
        primary_character_id=1,
        vn_asset_pack_id=10,
        content_rating="general",
        seed="seed",
        settings={},
    )
    other = _open(path)
    try:
        yield first, other, session.id
    finally:
        first.repo.db.close_connection()
        other.repo.db.close_connection()


async def _submit(player, sid, key, text="rain"):
    return await player.submit_turn(sid, input_text=text, client_scene_version=0, idempotency_key=key)


def _snapshot(player, sid):
    return (
        player.get_session(sid),
        player.repo.get_scene_state(sid, owner_user_id=42),
        player.repo.list_events(sid),
    )


@pytest.mark.parametrize("different", [False, True])
def test_simultaneous_first_use_of_turn_key(players, monkeypatch, different):
    first, other, sid = players
    barrier = Barrier(2, timeout=10)
    calls = []

    class CountingAdapter(DeterministicVNPlayTurnAdapter):
        async def generate_turn(self, context):
            calls.append(context.turn_request_id)
            return await super().generate_turn(context)

    def submit(player, text):
        # Force both service lookups to observe absence before either INSERT.
        lookup = player.repo.get_turn_request_by_key

        def before_insert(**kwargs):
            result = lookup(**kwargs)
            monkeypatch.setattr(player.repo, "get_turn_request_by_key", lookup)
            barrier.wait()
            return result

        monkeypatch.setattr(player.repo, "get_turn_request_by_key", before_insert)
        player.adapter = CountingAdapter()
        try:
            return asyncio.run(_submit(player, sid, "same", text)).turn_request_id
        except VNPlayConflictError as exc:
            return str(exc)
        finally:
            player.repo.db.close_connection()

    with ThreadPoolExecutor(max_workers=2) as workers:
        a = workers.submit(submit, first, "rain")
        b = workers.submit(submit, other, "snow" if different else "rain")
        results = [a.result(), b.result()]
    assert len(calls) == 1
    winner = first.repo.get_turn_request_by_key(session_id=sid, owner_user_id=42, idempotency_key="same")
    assert winner["id"] == calls[0]
    assert winner["status"] == "completed"
    results.remove(winner["id"])
    assert results[0] in ({"idempotency_key_conflict"} if different else {winner["id"], "turn_in_progress"})


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_stale_provider_cannot_publish_or_unlock_a_successor(players, fails):
    first, other, sid = players
    entered, release = asyncio.Event(), asyncio.Event()

    class Delayed(DeterministicVNPlayTurnAdapter):
        async def generate_turn(self, context):
            entered.set()
            await release.wait()
            if fails:
                raise RuntimeError("provider failed")
            return await super().generate_turn(context)

    first.adapter = Delayed()
    delayed = asyncio.create_task(_submit(first, sid, "old"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=10)
        retired = other.repo.recover_expired_active_turn_lock(
            session_id=sid,
            owner_user_id=42,
            error_code="turn_lock_abandoned",
            now=datetime.now(timezone.utc) + timedelta(hours=1),
        )
        successor = other.repo.create_turn_request(
            session_id=sid,
            owner_user_id=42,
            idempotency_key="next",
            request_payload_hash="new",
            base_scene_version=0,
        )
        assert other.repo.try_acquire_turn_lock(
            session_id=sid,
            owner_user_id=42,
            turn_request_id=successor["id"],
            expected_scene_version=0,
            lease_owner="vn-play-turn",
            locked_until="2999-01-01 00:00:00",
        )
        before = _snapshot(other, sid)
    finally:
        release.set()
    with pytest.raises(VNPlayConflictError, match="turn_lock_abandoned"):
        await delayed
    assert _snapshot(other, sid) == before
    assert other.repo.get_turn_request(retired["id"]) == retired
    assert other.repo.get_turn_request(successor["id"])["status"] == "pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("cut", ["append_event", "set_scene_state", "update_turn_request", "update_session"])
async def test_interrupted_publication_rolls_back_and_allows_retry(players, monkeypatch, cut, fails):
    first, other, sid = players
    snapshots = []
    original = getattr(first.repo, cut)

    def interrupted(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("interrupted publication")

    class Interrupt(DeterministicVNPlayTurnAdapter):
        async def generate_turn(self, context):
            snapshots.append(_snapshot(other, sid))
            monkeypatch.setattr(first.repo, cut, interrupted)
            if fails:
                raise ValueError("provider error")
            return await super().generate_turn(context)

    first.adapter = Interrupt()
    with pytest.raises(RuntimeError, match="interrupted publication"):
        await _submit(first, sid, "old")
    assert _snapshot(other, sid) == snapshots[0]
    old = other.repo.get_turn_request(snapshots[0][0].active_turn_request_id)
    assert old["status"] == "model_calling"
    assert old["response_payload"] is None
    other.repo.recover_expired_active_turn_lock(
        session_id=sid,
        owner_user_id=42,
        error_code="turn_lock_abandoned",
        now=datetime.now(timezone.utc) + timedelta(hours=1),
    )
    result = await _submit(other, sid, "new")
    replay = await _submit(other, sid, "new")
    assert result.turn_request_id == replay.turn_request_id
    assert [e["event_type"] for e in other.repo.list_events(sid)].count("turn_completed") == 1


@pytest.mark.parametrize("action_kind", ["restore_checkpoint", "create_save_slot", "restore_save_slot"])
def test_interrupted_action_is_exclusive_then_expires_and_replays(players, monkeypatch, action_kind):
    first, other, sid = players
    checkpoint = first.create_checkpoint(sid, label="origin")
    save_slot = (
        first.create_save_slot(sid, slot_key="seed", title="Seed", idempotency_key="seed-slot")
        if action_kind == "restore_save_slot"
        else None
    )
    method = (
        "commit_save_slot_create_action"
        if action_kind == "create_save_slot"
        else "commit_session_restore_action"
    )
    original = getattr(first.repo, method)
    captured = {}

    def crash(**kwargs):
        captured.update(kwargs)
        raise SystemExit("crash")

    def run(player, key):
        if action_kind == "restore_checkpoint":
            return player.restore_checkpoint(sid, checkpoint["id"], client_scene_version=0, idempotency_key=key)
        if action_kind == "restore_save_slot":
            assert save_slot is not None
            return player.restore_save_slot(
                sid,
                save_slot["id"],
                client_scene_version=0,
                idempotency_key=key,
            )
        return player.create_save_slot(sid, slot_key="1", title="Snapshot", idempotency_key=key)

    monkeypatch.setattr(first.repo, method, crash)
    with pytest.raises(SystemExit, match="crash"):
        run(first, "lost")
    first.repo.db.close_connection()
    action_id = captured["action_id"]
    action = other.repo.get_session_action(action_id, owner_user_id=42)
    assert action["locked_until"] and action["lease_owner"]
    with pytest.raises(VNPlayConflictError, match="restore_action_in_progress"):
        run(other, "lost")
    # Verify the rejected same-key retry did NOT abandon the live action or clear the session lock.
    live_action = other.repo.get_session_action(action_id, owner_user_id=42)
    assert live_action["status"] == "pending"
    assert other.get_session(sid).active_session_action_id == action_id
    other.repo.update_session_action(action_id, {"locked_until": "2000-01-01 00:00:00"}, owner_user_id=42)
    with pytest.raises(VNPlayConflictError, match="action_request_abandoned"):
        run(other, "lost")
    published = run(other, "fresh")
    assert run(other, "fresh") == {**published, "replayed": True}
    before = _snapshot(other, sid)
    with pytest.raises(RuntimeError, match="session_action_lock_not_active"):
        original(**captured)
    first._mark_session_action_failed(session_id=sid, action_id=action_id, error_code="late")
    assert other.repo.get_session_action(action_id, owner_user_id=42)["status"] == "abandoned"
    assert _snapshot(other, sid) == before
    assert run(other, "fresh") == {**published, "replayed": True}


def test_restore_replays_when_action_completes_between_lookup_and_lock(players, monkeypatch):
    first, other, sid = players
    checkpoint = first.create_checkpoint(sid, label="race")
    original_lookup = other._create_or_replay_session_action
    completed_result = {}

    def lookup_then_peer_completes(**kwargs):
        action = original_lookup(**kwargs)
        if not completed_result:
            completed_result["value"] = first.restore_checkpoint(
                sid, checkpoint["id"], client_scene_version=0, idempotency_key=kwargs["idempotency_key"]
            )
        return action

    monkeypatch.setattr(other, "_create_or_replay_session_action", lookup_then_peer_completes)
    replayed = other.restore_checkpoint(sid, checkpoint["id"], client_scene_version=0, idempotency_key="race-key")
    assert replayed == {**completed_result["value"], "replayed": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [True, False])
async def test_turn_can_follow_interrupted_save(players, legacy):
    first, other, sid = players
    action = first.repo.create_session_action(
        session_id=sid,
        owner_user_id=42,
        action_type="save_slot_create",
        idempotency_key="checkpoint",
        request_payload_hash="fingerprint",
    )
    assert first.repo.try_acquire_session_action_lock(
        session_id=sid,
        owner_user_id=42,
        action_id=action["id"],
        expected_scene_version=0,
    )
    if legacy:
        # Simulate a pre-lease on-disk row. Old locks get the same grace period.
        first.repo.update_session_action(action["id"], {"lease_owner": None, "locked_until": None}, owner_user_id=42)
    with pytest.raises(VNPlayConflictError, match="restore_action_in_progress"):
        await _submit(other, sid, "early")
    if legacy:
        assert other.repo.recover_expired_session_action_lock(
            session_id=sid,
            owner_user_id=42,
            action_id=action["id"],
            error_code="action_request_abandoned",
            now=datetime.now(timezone.utc) + timedelta(hours=1),
        )
    else:
        first.repo.update_session_action(action["id"], {"locked_until": "2000-01-01"}, owner_user_id=42)
    first.repo.db.close_connection()
    result = await _submit(other, sid, "later")
    assert result.scene_version == 1
    assert other.repo.get_session_action(action["id"], owner_user_id=42)["error"] == {
        "code": "action_request_abandoned"
    }
    assert other.get_session(sid).active_session_action_id is None


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["scene_version", "deadline"])
async def test_finalization_requires_current_base_and_unexpired_lease(players, reason):
    first, other, sid = players
    snapshots = []

    class Stale(DeterministicVNPlayTurnAdapter):
        async def generate_turn(self, context):
            if reason == "scene_version":
                other.repo.update_session(sid, {"scene_version": 3}, owner_user_id=42)
            else:
                other.repo.update_turn_request(
                    context.turn_request_id, {"locked_until": "2000-01-01"}, owner_user_id=42
                )
            snapshots.append(_snapshot(other, sid))
            return await super().generate_turn(context)

    first.adapter = Stale()
    with pytest.raises(VNPlayConflictError, match="turn_lock_abandoned"):
        await _submit(first, sid, "late")
    assert _snapshot(other, sid) == snapshots[0]


def _leave_checkpoint_claim(path, sid):
    """Exit after the claim commits without publishing a checkpoint."""
    player = _open(path)
    action = player.repo.create_session_action(
        session_id=sid,
        owner_user_id=42,
        action_type="save_slot_create",
        idempotency_key="interrupted",
        request_payload_hash="save",
    )
    assert player.repo.try_acquire_session_action_lock(
        session_id=sid, owner_user_id=42, action_id=action["id"], expected_scene_version=0
    )
    player.repo.db.close_connection()


def test_new_process_can_recover_crashed_saver_without_releasing_new_claim(players, tmp_path):
    first, other, sid = players
    first.repo.db.close_connection()
    other.repo.db.close_connection()
    path = tmp_path / "scene.db"
    saver = multiprocessing.get_context("spawn").Process(target=_leave_checkpoint_claim, args=(path, sid))
    saver.start()
    try:
        saver.join(45)
        assert saver.exitcode == 0
    finally:
        if saver.is_alive():
            saver.terminate()
            saver.join(5)

    reopened = _open(path)
    try:
        repo = reopened.repo
        old_id = reopened.get_session(sid).active_session_action_id
        assert old_id is not None
        future = datetime.now(timezone.utc) + timedelta(hours=1)
        assert repo.recover_expired_session_action_lock(
            session_id=sid,
            owner_user_id=42,
            action_id=old_id,
            error_code="action_request_abandoned",
            now=future,
        )
        successor = repo.create_session_action(
            session_id=sid,
            owner_user_id=42,
            action_type="save_slot_create",
            idempotency_key="live",
            request_payload_hash="save",
        )
        assert repo.try_acquire_session_action_lock(
            session_id=sid,
            owner_user_id=42,
            action_id=successor["id"],
            expected_scene_version=0,
        )
        assert not repo.recover_expired_session_action_lock(
            session_id=sid,
            owner_user_id=42,
            action_id=old_id,
            error_code="action_request_abandoned",
            now=future,
        )
        reopened._mark_session_action_failed(session_id=sid, action_id=old_id, error_code="late")
        assert reopened.get_session(sid).active_session_action_id == successor["id"]
        assert repo.list_checkpoints(sid, owner_user_id=42) == []
    finally:
        reopened.repo.db.close_connection()


@pytest.mark.asyncio
async def test_visual_resolution_finishes_before_model_event_is_published(players, monkeypatch):
    first, other, sid = players
    resolved = []

    class Visual(DeterministicVNPlayTurnAdapter):
        async def generate_turn(self, context):
            return TurnResult(narrative_text="Rain", visual_directives=[{"type": "background", "key": "rain"}])

    def manifest(pack_id):
        resolved.append(pack_id)
        assert not first.repo.db.get_connection().in_transaction
        assert "model_turn" not in {e["event_type"] for e in other.repo.list_events(sid)}
        resolved.append("observed")
        return {}

    first.adapter = Visual()
    monkeypatch.setattr(first, "_build_pack_manifest", manifest)
    result = await _submit(first, sid, "visual")
    assert resolved == [10, "observed"]
    assert [e["event_type"] for e in result.events][-5:] == [
        "model_turn",
        "visual_directive_requested",
        "visual_directive_rejected",
        "scene_state_changed",
        "turn_completed",
    ]


@pytest.mark.asyncio
async def test_acceptance_projection_does_not_move_live_base(players):
    first, other, sid = players
    first.repo.set_scene_state(session_id=sid, owner_user_id=42, scene_version=1)

    class ReplayingAdapter(DeterministicVNPlayTurnAdapter):
        async def generate_turn(self, context):
            turn = first.repo.get_turn_request(context.turn_request_id)
            other.repo.set_scene_state(
                session_id=sid, owner_user_id=42, last_event_id=turn["input_event_id"], scene_version=0
            )
            return await super().generate_turn(context)

    first.adapter = ReplayingAdapter()
    result = await first.submit_turn(sid, input_text="rain", client_scene_version=1, idempotency_key="replay")
    assert result.scene_version == 2
    assert first.get_session(sid).active_turn_request_id is None
