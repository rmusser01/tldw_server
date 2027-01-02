"""Regression tests for VN_Play retroactive review fixes (TASK-17862)."""

from __future__ import annotations

from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.DB_Management.VNPlay_DB import VNPlayRepository
from tldw_Server_API.app.core.DB_Management.VNPolicy_DB import VNProfileSnapshotRepository
from tldw_Server_API.app.core.exceptions import LLMQuotaExceededError
from tldw_Server_API.app.core.Usage.llm_call_context import current_llm_user_id
from tldw_Server_API.app.core.VN_Play import adapters
from tldw_Server_API.app.core.VN_Play.constants import (
    ERROR_ACTION_REQUEST_ABANDONED,
    MODE_SCRIPTED_STORY,
    SESSION_ACTION_STATUS_COMPLETED,
    TURN_STATUS_QUOTA_EXCEEDED,
)
from tldw_Server_API.app.core.VN_Play.service import (
    VNPlayConflictError,
    VNPlayNotFoundError,
    VNPlayService,
)


pytestmark = pytest.mark.unit


@pytest.fixture
def chacha_db() -> Iterator[CharactersRAGDB]:
    db = CharactersRAGDB(":memory:", client_id="vn-retro-regressions")
    try:
        yield db
    finally:
        db.close_connection()


def _make_quota_error() -> LLMQuotaExceededError:
    return LLMQuotaExceededError(
        category="tokens",
        current=100,
        limit=100,
        message="quota exhausted",
        retry_after=60,
    )


@pytest.mark.asyncio
async def test_script_action_replays_when_peer_completes_between_lookup_and_lock(
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real lock-contention completion race must replay without running duplicate mutations (#5299 C1)."""
    repo = VNPlayRepository.initialized(chacha_db)
    session = repo.create_session(
        owner_user_id=42,
        mode=MODE_SCRIPTED_STORY,
        title="Replay Race",
        primary_character_id=1,
        vn_asset_pack_id=10,
        script_id=100,
        script_version_id=200,
        script_position={"label": "start", "index": 0},
    )
    service = VNPlayService(repo=repo, owner_user_id=42)
    replayed_payload = {"session": {"id": session["id"]}, "replayed": True, "marker": "from_peer"}

    def peer_completes_and_fails_lock(*, session_id: int, action_id: int, **_kwargs: Any) -> bool:
        repo.update_session_action(
            action_id,
            {
                "status": SESSION_ACTION_STATUS_COMPLETED,
                "response_payload": replayed_payload,
            },
            owner_user_id=42,
        )
        return False

    monkeypatch.setattr(repo, "try_acquire_session_action_lock", peer_completes_and_fails_lock)

    events_before = repo.list_events(session["id"])
    result = await service._run_script_action(
        session_id=session["id"],
        action_type="script_advance",
        client_scene_version=0,
        idempotency_key="race-key",
        choice_id=None,
    )
    assert result == replayed_payload
    assert repo.list_events(session["id"]) == events_before


def test_validate_restore_can_start_surfaces_terminal_and_deleted_action_errors(
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """After failed lock acquisition, terminal or deleted actions must surface exact errors (#5299 I1)."""
    repo = VNPlayRepository.initialized(chacha_db)
    session = repo.create_session(
        owner_user_id=42,
        mode="story",
        title="Terminal Action",
        primary_character_id=1,
        vn_asset_pack_id=10,
    )
    action = repo.create_session_action(
        session_id=session["id"],
        owner_user_id=42,
        action_type="branch_restore",
        idempotency_key="failed-peer",
        request_payload_hash="branch_restore:hash",
    )
    service = VNPlayService(repo=repo, owner_user_id=42)

    def fail_lock_and_abandon(**_kwargs: Any) -> bool:
        repo.update_session_action(
            int(action["id"]),
            {"status": "abandoned", "error": {"code": ERROR_ACTION_REQUEST_ABANDONED}},
            owner_user_id=42,
        )
        return False

    monkeypatch.setattr(repo, "try_acquire_session_action_lock", fail_lock_and_abandon)
    with pytest.raises(VNPlayConflictError, match=ERROR_ACTION_REQUEST_ABANDONED):
        service._validate_restore_can_start(
            session_id=session["id"],
            action_id=int(action["id"]),
            expected_scene_version=0,
        )

    action2 = repo.create_session_action(
        session_id=session["id"],
        owner_user_id=42,
        action_type="branch_restore",
        idempotency_key="deleted-peer",
        request_payload_hash="branch_restore:hash2",
    )

    def fail_lock_and_delete(**_kwargs: Any) -> bool:
        chacha_db.execute_query(
            "DELETE FROM vn_play_session_actions WHERE id = ?",
            (int(action2["id"]),),
            commit=True,
        )
        return False

    monkeypatch.setattr(repo, "try_acquire_session_action_lock", fail_lock_and_delete)
    with pytest.raises(VNPlayNotFoundError, match="session_action_not_found"):
        service._validate_restore_can_start(
            session_id=session["id"],
            action_id=int(action2["id"]),
            expected_scene_version=0,
        )


def test_restore_branch_uses_locked_client_scene_version_for_previous_version(
    chacha_db: CharactersRAGDB,
) -> None:
    """restore_branch must record previous_scene_version from locked client_scene_version (#5299 I2)."""
    repo = VNPlayRepository.initialized(chacha_db)
    service = VNPlayService(repo=repo, owner_user_id=42)
    created = service.create_session(
        mode="story",
        title="Branch Restore",
        primary_character_id=1,
        vn_asset_pack_id=10,
    )
    session_id = int(created.id)
    branch = repo.create_branch(
        session_id=session_id,
        owner_user_id=42,
        branch_label="restore-target",
    )
    branch_id = int(branch["id"])
    repo.append_event(
        session_id=session_id,
        owner_user_id=42,
        event_type="user_turn",
        event_payload={"text": "branch point"},
        branch_node_id=branch_id,
    )
    restored = service.restore_branch(
        session_id,
        branch_id=branch_id,
        client_scene_version=int(created.scene_version),
        idempotency_key="restore-branch-v0",
    )
    assert restored["session"]["scene_version"] == int(created.scene_version) + 1
    restore_events = [
        ev for ev in repo.list_events(session_id)
        if isinstance(ev.get("event_payload"), dict) and "previous_scene_version" in ev["event_payload"]
    ]
    assert restore_events
    assert restore_events[-1]["event_payload"]["previous_scene_version"] == int(created.scene_version)


def test_production_repo_queries_preserve_branch_cursor_and_snapshot_pk_seeks(
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Spy on actual production repo SQL and verify EXPLAIN QUERY PLAN + returned rows (#5305)."""
    repo = VNPlayRepository.initialized(chacha_db)
    snapshot_repo = VNProfileSnapshotRepository.initialized(chacha_db)

    session = repo.create_session(
        owner_user_id=42,
        mode="story",
        title="Plan Check",
        primary_character_id=1,
        vn_asset_pack_id=10,
    )
    b1 = repo.create_branch(session_id=session["id"], owner_user_id=42, branch_label="b1")
    b2 = repo.create_branch(session_id=session["id"], owner_user_id=42, branch_label="b2")
    e1 = repo.append_event(
        session_id=session["id"],
        owner_user_id=42,
        event_type="user_turn",
        event_payload={"text": "one"},
        branch_node_id=int(b1["id"]),
    )
    e2 = repo.append_event(
        session_id=session["id"],
        owner_user_id=42,
        event_type="user_turn",
        event_payload={"text": "two"},
        branch_node_id=int(b2["id"]),
    )
    s1 = snapshot_repo.create_profile_snapshot(
        owner_user_id=42,
        snapshot_type="generation",
        profile_id="p1",
        profile_version=1,
        resource_type="script_version",
        resource_id=1,
        definition={"provider": "openai"},
    )
    s_other = snapshot_repo.create_profile_snapshot(
        owner_user_id=99,
        snapshot_type="generation",
        profile_id="p2",
        profile_version=1,
        resource_type="script_version",
        resource_id=2,
        definition={"provider": "openai"},
    )

    captured: list[tuple[str, tuple[Any, ...]]] = []
    orig_execute = chacha_db.execute_query

    def spy_execute(query: str, params: Any = None, *args: Any, **kwargs: Any) -> Any:
        if "EXPLAIN QUERY PLAN" not in query:
            captured.append((query, tuple(params) if params is not None else ()))
        return orig_execute(query, params, *args, **kwargs)

    monkeypatch.setattr(chacha_db, "execute_query", spy_execute)

    def explain_last() -> str:
        sql, params = captured[-1]
        rows = orig_execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
        return " ".join(str(row["detail"]) for row in rows)

    rows_single = repo.list_events_for_branch_nodes(
        session["id"],
        [int(b1["id"])],
        after_sequence=0,
        limit=50,
    )
    assert [r["id"] for r in rows_single] == [e1["id"]]
    plan_single = explain_last()
    assert "idx_vn_play_events_session_branch_sequence" in plan_single
    assert "sequence_number>?" in plan_single
    assert "TEMP B-TREE" not in plan_single

    rows_single_nocursor = repo.list_events_for_branch_nodes(
        session["id"],
        [int(b1["id"])],
        after_sequence=None,
        limit=50,
    )
    assert [r["id"] for r in rows_single_nocursor] == [e1["id"]]
    assert "idx_vn_play_events_session_branch_sequence" in explain_last()

    rows_multi = repo.list_events_for_branch_nodes(
        session["id"],
        [int(b1["id"]), int(b2["id"])],
        after_sequence=int(e1["sequence_number"]),
        limit=50,
    )
    assert [r["id"] for r in rows_multi] == [e2["id"]]
    plan_multi = explain_last()
    assert "sequence_number>?" in plan_multi
    assert "TEMP B-TREE" not in plan_multi

    assert repo.list_events_for_branch_nodes(session["id"], [], after_sequence=0, limit=50) == []

    snaps = snapshot_repo.get_profile_snapshots(
        [int(s1["id"]), int(s_other["id"])],
        owner_user_id=42,
    )
    assert set(snaps.keys()) == {int(s1["id"])}
    assert "INTEGER PRIMARY KEY" in explain_last()


@pytest.mark.asyncio
async def test_vn_adapters_and_service_propagate_context_quota_and_blank_fallback(
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify adapter + VNPlayService quota propagation, lock release, and blank setting fallback (#5370)."""
    seen: list[tuple[Any, Any, Any]] = []

    async def fake_chat(**kwargs: Any) -> dict[str, Any]:
        seen.append((current_llm_user_id(), kwargs.get("provider"), kwargs.get("model")))
        return {"choices": [{"message": {"content": '{"narration": "ok"}'}}]}

    monkeypatch.setattr(adapters, "perform_chat_api_call_async", fake_chat)
    monkeypatch.setattr(adapters, "get_default_provider", lambda: "default-prov")

    turn_adapter = adapters.ChatVNPlayTurnAdapter(provider="   ", model="  ")
    assert turn_adapter.provider is None
    assert turn_adapter.model is None
    ctx = SimpleNamespace(
        session=SimpleNamespace(owner_user_id=77, mode="freeform", settings={"provider": "   ", "model": "  "}),
        input_payload={},
        scene_state=None,
        recent_events=[],
    )
    await turn_adapter.generate_turn(ctx)
    assert seen[-1] == (77, "default-prov", None)

    gen_adapter = adapters.ScriptedVNGenerationAdapter()
    req = adapters.VNGenerationCallRequest(
        profile_snapshot={"definition": {"provider": "openai", "model": "gpt-4o-mini"}},
        messages=[{"role": "user", "content": "hi"}],
        output_schema="scene_dialogue",
        usage_context={"owner_user_id": 88},
    )
    await gen_adapter.generate(req)
    assert seen[-1] == (88, "openai", "gpt-4o-mini")

    async def quota_fail(**_kwargs: Any) -> dict[str, Any]:
        raise _make_quota_error()

    monkeypatch.setattr(adapters, "perform_chat_api_call_async", quota_fail)
    with pytest.raises(LLMQuotaExceededError):
        await turn_adapter.generate_turn(ctx)
    with pytest.raises(LLMQuotaExceededError):
        await gen_adapter.generate(req)

    # Service-level submit_turn: propagates 402, releases turn lock, records quota_exceeded.
    repo = VNPlayRepository.initialized(chacha_db)
    service = VNPlayService(
        repo=repo,
        owner_user_id=42,
        adapter=turn_adapter,
        generation_adapter=gen_adapter,
    )
    created = service.create_session(
        mode="freeform",
        title="Quota Turn",
        primary_character_id=1,
        vn_asset_pack_id=10,
    )
    sid = int(created.id)
    with pytest.raises(LLMQuotaExceededError):
        await service.submit_turn(
            sid,
            input_text="hello",
            client_scene_version=int(created.scene_version),
            idempotency_key="quota-turn-1",
        )
    after_turn = repo.get_session(sid, owner_user_id=42)
    assert after_turn is not None
    assert after_turn["active_turn_request_id"] is None
    turn_row = repo.get_turn_request_by_key(
        session_id=sid,
        owner_user_id=42,
        idempotency_key="quota-turn-1",
    )
    assert turn_row is not None
    assert turn_row["error"]["code"] == TURN_STATUS_QUOTA_EXCEEDED

    # Service-level scripted generation via _run_script_action: propagates 402, releases action lock,
    # and persists quota_exceeded (not internal_error) on the session action.
    snapshot = VNProfileSnapshotRepository.initialized(chacha_db).create_profile_snapshot(
        owner_user_id=42,
        snapshot_type="generation",
        profile_id="story_default",
        profile_version=1,
        resource_type="script_version",
        resource_id=200,
        definition={
            "provider": "openai",
            "model": "gpt-4o-mini",
            "moderation_required": False,
            "automatic_generation_batch_cap": 1,
            "supported_output_schemas": ["narrative_dialogue"],
        },
    )
    scripted_row = repo.create_session(
        owner_user_id=42,
        mode=MODE_SCRIPTED_STORY,
        title="Quota Scripted",
        primary_character_id=1,
        vn_asset_pack_id=10,
        script_id=100,
        script_version_id=200,
        script_generation_profile_snapshot_id=int(snapshot["id"]),
        script_position={"label": "start", "index": 0},
    )
    version = {
        "id": 200,
        "script_id": 100,
        "generation_profile_snapshot_id": int(snapshot["id"]),
        "generation_profile_snapshots": {"default": int(snapshot["id"])},
        "program": {
            "schema_version": "vn_script_program.v1",
            "entry_label": "start",
            "primary_asset_pack_id": 10,
            "variables": {},
            "labels": {
                "start": [
                    {
                        "op": "generate",
                        "profile": "default",
                        "schema": "narrative_dialogue",
                        "prompt": "Write a beat.",
                        "confirm": False,
                    }
                ]
            },
        },
    }
    monkeypatch.setattr(service, "_script_version_for_session", lambda _s: version)
    monkeypatch.setattr(service, "_build_pack_manifest", lambda pack_id: {"assets": {}, "pack_id": pack_id})
    with pytest.raises(LLMQuotaExceededError):
        await service._run_script_action(
            session_id=int(scripted_row["id"]),
            action_type="script_advance",
            client_scene_version=0,
            idempotency_key="quota-script-1",
            choice_id=None,
        )
    after_script = repo.get_session(int(scripted_row["id"]), owner_user_id=42)
    assert after_script is not None
    assert after_script["active_session_action_id"] is None
    action_row = repo.get_session_action_by_key(
        session_id=int(scripted_row["id"]),
        owner_user_id=42,
        idempotency_key="quota-script-1",
    )
    assert action_row is not None
    assert action_row["error"]["code"] == TURN_STATUS_QUOTA_EXCEEDED

    # Idempotent replay of quota-exceeded turn and scripted action must preserve HTTP 402.
    from tldw_Server_API.app.api.v1.endpoints.vn_play import _http_error_for_service_exception
    from tldw_Server_API.app.core.VN_Play.errors import VNPlayTurnError

    with pytest.raises(VNPlayTurnError, match=TURN_STATUS_QUOTA_EXCEEDED) as turn_replay:
        await service.submit_turn(
            sid,
            input_text="hello",
            client_scene_version=int(created.scene_version),
            idempotency_key="quota-turn-1",
        )
    turn_http = _http_error_for_service_exception(turn_replay.value)
    assert turn_http.status_code == 402
    assert turn_http.detail["code"] == TURN_STATUS_QUOTA_EXCEEDED

    with pytest.raises(VNPlayConflictError, match=TURN_STATUS_QUOTA_EXCEEDED) as script_replay:
        await service._run_script_action(
            session_id=int(scripted_row["id"]),
            action_type="script_advance",
            client_scene_version=0,
            idempotency_key="quota-script-1",
            choice_id=None,
        )
    script_http = _http_error_for_service_exception(script_replay.value)
    assert script_http.status_code == 402
    assert script_http.detail["code"] == TURN_STATUS_QUOTA_EXCEEDED


@pytest.mark.asyncio
async def test_duplicate_script_action_cannot_abandon_active_lock_and_refreshes_position_under_lock(
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unlocked duplicate _run_script_action must not abandon an in-flight peer, and winners use locked script_position."""
    repo = VNPlayRepository.initialized(chacha_db)
    service = VNPlayService(repo=repo, owner_user_id=42)
    scripted_row = repo.create_session(
        owner_user_id=42,
        mode=MODE_SCRIPTED_STORY,
        title="Lock Safety",
        primary_character_id=1,
        vn_asset_pack_id=10,
        script_id=100,
        script_version_id=200,
        script_position={"label": "start", "index": 0},
    )
    session_id = int(scripted_row["id"])
    version = {
        "id": 200,
        "script_id": 100,
        "program": {
            "schema_version": "vn_script_program.v1",
            "entry_label": "start",
            "primary_asset_pack_id": 10,
            "variables": {},
            "labels": {
                "start": [
                    {"op": "narrate", "text": "Beat one."},
                    {"op": "narrate", "text": "Beat two."},
                ]
            },
        },
    }
    monkeypatch.setattr(service, "_script_version_for_session", lambda _s: version)
    monkeypatch.setattr(service, "_build_pack_manifest", lambda pack_id: {"assets": {}, "pack_id": pack_id})

    # Part 1 (I1): Peer holds the action lock and has already written waiting_choices before terminal completion.
    # A duplicate request with the same idempotency_key must get restore_action_in_progress without abandoning the lock.
    from tldw_Server_API.app.core.VN_Play.constants import ERROR_RESTORE_ACTION_IN_PROGRESS
    from tldw_Server_API.app.core.VN_Play.service import _payload_hash

    payload_hash = _payload_hash(
        {"action_type": "script_advance", "choice_id": None, "client_scene_version": 0}
    )
    action = repo.create_session_action(
        session_id=session_id,
        owner_user_id=42,
        action_type="script_advance",
        idempotency_key="inflight-script-1",
        request_payload_hash=payload_hash,
    )
    assert repo.try_acquire_session_action_lock(
        session_id=session_id,
        owner_user_id=42,
        action_id=int(action["id"]),
        expected_scene_version=0,
    )
    repo.update_session(
        session_id,
        {"script_position": {"label": "start", "index": 0, "waiting_choices": [{"id": "c1", "text": "Go"}]}},
        owner_user_id=42,
    )
    with pytest.raises(VNPlayConflictError, match=ERROR_RESTORE_ACTION_IN_PROGRESS):
        await service._run_script_action(
            session_id=session_id,
            action_type="script_advance",
            client_scene_version=0,
            idempotency_key="inflight-script-1",
            choice_id=None,
        )
    still_locked = repo.get_session(session_id, owner_user_id=42)
    assert still_locked is not None
    assert still_locked["active_session_action_id"] == int(action["id"])
    still_pending = repo.get_session_action(int(action["id"]), owner_user_id=42)
    assert still_pending is not None
    assert still_pending["status"] == "pending"

    # Release the simulated peer lock and reset position for Part 2 (I3): stale pre-lock read must refresh under lock.
    repo.mark_session_action_terminal(
        session_id=session_id,
        owner_user_id=42,
        action_id=int(action["id"]),
        status="abandoned",
        error={"code": "cleanup"},
    )
    repo.update_session(session_id, {"script_position": {"label": "start", "index": 0}}, owner_user_id=42)

    orig_validate = service._validate_restore_can_start

    def update_position_before_lock(**kwargs: Any) -> Any:
        repo.update_session(session_id, {"script_position": {"label": "start", "index": 1}}, owner_user_id=42)
        return orig_validate(**kwargs)

    monkeypatch.setattr(service, "_validate_restore_can_start", update_position_before_lock)
    res = await service._run_script_action(
        session_id=session_id,
        action_type="script_advance",
        client_scene_version=0,
        idempotency_key="fresh-position-1",
        choice_id=None,
    )
    # Index 1 executes "Beat two." rather than re-running stale index 0 ("Beat one.").
    narrated = [
        ev["event_payload"].get("narrative_text")
        for ev in res["events"]
        if ev["event_type"] == "model_turn"
    ]
    assert narrated == ["Beat two."]
