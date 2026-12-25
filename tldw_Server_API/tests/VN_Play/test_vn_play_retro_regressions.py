"""Regression tests for VN_Play retroactive review fixes (TASK-17862)."""

from __future__ import annotations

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
)
from tldw_Server_API.app.core.VN_Play.service import VNPlayConflictError, VNPlayService


@pytest.fixture
def chacha_db() -> CharactersRAGDB:
    db = CharactersRAGDB(":memory:", client_id="vn-retro-regressions")
    try:
        yield db
    finally:
        db.close_connection()


@pytest.mark.asyncio
async def test_script_action_replays_when_completed_between_lookup_and_lock(
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
    monkeypatch.setattr(service, "_validate_restore_can_start", lambda **_kwargs: replayed_payload)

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


def test_validate_restore_can_start_surfaces_terminal_error_after_failed_lock(
    chacha_db: CharactersRAGDB,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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


def test_sqlite_query_plans_preserve_branch_cursor_and_snapshot_pk_seeks(
    chacha_db: CharactersRAGDB,
) -> None:
    VNPlayRepository.initialized(chacha_db)
    VNProfileSnapshotRepository.initialized(chacha_db)

    single_branch_plan = " ".join(
        str(row["detail"])
        for row in chacha_db.execute_query(
            """
            EXPLAIN QUERY PLAN
            SELECT *
            FROM vn_play_events
            WHERE session_id = ?
              AND branch_node_id = ?
              AND sequence_number > ?
            ORDER BY sequence_number ASC
            LIMIT COALESCE(?, -1)
            """,
            (1, 2, 10, 50),
        ).fetchall()
    )
    assert "idx_vn_play_events_session_branch_sequence" in single_branch_plan
    assert "sequence_number>?" in single_branch_plan

    multi_branch_plan = " ".join(
        str(row["detail"])
        for row in chacha_db.execute_query(
            """
            EXPLAIN QUERY PLAN
            SELECT *
            FROM vn_play_events
            WHERE session_id = ?
              AND branch_node_id IN (SELECT value FROM json_each(?))
              AND sequence_number > ?
            ORDER BY sequence_number ASC
            LIMIT COALESCE(?, -1)
            """,
            (1, "[1, 2]", 10, 50),
        ).fetchall()
    )
    assert "sequence_number>?" in multi_branch_plan

    snapshot_plan = " ".join(
        str(row["detail"])
        for row in chacha_db.execute_query(
            """
            EXPLAIN QUERY PLAN
            SELECT s.*
            FROM json_each(?) AS j
            CROSS JOIN vn_profile_snapshots AS s
              ON s.id = CAST(j.value AS INTEGER)
            WHERE s.owner_user_id = ?
            """,
            ("[1, 2]", 42),
        ).fetchall()
    )
    assert "INTEGER PRIMARY KEY" in snapshot_plan


@pytest.mark.asyncio
async def test_vn_adapters_propagate_context_quota_and_blank_provider_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[Any, Any, Any]] = []

    async def fake_chat(**kwargs: Any) -> dict[str, Any]:
        seen.append((current_llm_user_id(), kwargs.get("provider"), kwargs.get("model")))
        return {"choices": [{"message": {"content": '{"narration": "ok"}'}}]}

    monkeypatch.setattr(adapters, "perform_chat_api_call_async", fake_chat)
    monkeypatch.setattr(adapters, "get_default_provider", lambda: "default-prov")

    turn_adapter = adapters.ChatVNPlayTurnAdapter()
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
        raise LLMQuotaExceededError(
            category="tokens",
            current=100,
            limit=100,
            message="quota exhausted",
            retry_after=60,
        )

    monkeypatch.setattr(adapters, "perform_chat_api_call_async", quota_fail)
    with pytest.raises(LLMQuotaExceededError):
        await turn_adapter.generate_turn(ctx)
    with pytest.raises(LLMQuotaExceededError):
        await gen_adapter.generate(req)
