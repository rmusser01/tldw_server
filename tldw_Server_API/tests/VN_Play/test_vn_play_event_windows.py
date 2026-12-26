"""Long-session regressions for VN prompt history and incremental scene replay."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from dataclasses import asdict
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from tldw_Server_API.app.core.DB_Management import VNPlay_DB
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.VN_Play import adapters, state
from tldw_Server_API.app.core.VN_Play.constants import BRANCH_RESTORE_TARGET_CHOICE_POINT
from tldw_Server_API.app.core.VN_Play.service import VNPlayService, VNPlayTurnError


@pytest.fixture
def service() -> Iterator[VNPlayService]:
    """Use a real, isolated SQLite event log."""
    db = CharactersRAGDB(":memory:", client_id="vn-event-windows")
    try:
        yield VNPlayService(repo=VNPlay_DB.VNPlayRepository.initialized(db), owner_user_id=42)
    finally:
        db.close_connection()


def _session(service: VNPlayService, mode: str = "freeform") -> int:
    return service.create_session(mode=mode, title="Archive", primary_character_id=1, vn_asset_pack_id=10).id


def _assert_replay(service: VNPlayService, session_id: int) -> None:
    events = service.repo.list_events(session_id)
    saved = service.repo.get_scene_state(session_id, owner_user_id=42)
    expected = asdict(state.derive_scene_state(events))
    assert saved is not None
    assert {key: saved[key] for key in expected} == expected
    assert saved["last_event_id"] == events[-1]["id"]
    assert service.get_session(session_id).scene_version == expected["scene_version"]


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", [0, 97])
async def test_chat_request_uses_latest_events_on_submit_and_retry(
    service: VNPlayService, monkeypatch: pytest.MonkeyPatch, prefix: int
) -> None:
    session_id = _session(service)
    for index in range(prefix):
        service.repo.append_event(
            session_id=session_id,
            owner_user_id=42,
            event_type="model_turn",
            event_payload={"narrative_text": str(index)},
        )
    _session(service)
    _session(VNPlayService(repo=service.repo, owner_user_id=7))
    requests = []

    async def capture(**kwargs: Any) -> str:
        requests.append(json.loads(kwargs["messages"][0]["content"]))
        if len(requests) == 1:
            raise RuntimeError("unavailable")
        return '{"narration":"Recovered."}'

    monkeypatch.setattr(adapters, "perform_chat_api_call_async", capture)
    service.adapter = adapters.ChatVNPlayTurnAdapter(provider="fake", model="fake")
    with pytest.raises(VNPlayTurnError, match="model_failed"):
        await service.submit_turn(session_id, input_text="Read", client_scene_version=0, idempotency_key="submit")
    _assert_replay(service, session_id)
    await service.retry_last_turn(session_id, client_scene_version=0, idempotency_key="retry")
    _assert_replay(service, session_id)
    events = service.repo.list_events(session_id)
    for request, end in zip(requests, (prefix + 3, prefix + 5), strict=True):
        assert request["recent_events"] == [
            {key: event[key] for key in ("sequence_number", "event_type", "event_payload")}
            for event in events[max(0, end - 12) : end]
        ]
        assert request["scene_state"] == asdict(state.derive_scene_state(events[:end]))
    assert service.repo.list_events(session_id, limit=2) == events[:2]
    assert service.repo.list_events(session_id, after_sequence=2, limit=2) == events[2:4]
    assert service.repo.list_recent_events(session_id, owner_user_id=7, limit=12) == []
    assert service.repo.get_scene_checkpoint(session_id, owner_user_id=7) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["freeform", "scripted_story", "scripted_choices"])
async def test_replay_work_stays_bounded_over_100_actions(
    service: VNPlayService, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    if mode == "freeform":
        session_id = _session(service)
    else:
        session_id = service.repo.create_session(
            owner_user_id=42,
            mode="scripted_story",
            title="Archive",
            primary_character_id=1,
            vn_asset_pack_id=10,
            script_position={"label": "start", "index": 0},
        )["id"]
        ops = [{"op": "generate", "text": "Read"}] * 100
        if mode == "scripted_choices":
            ops = [{"op": "choice", "id": "loop", "choices": [{"id": "read", "target": "start"}]}]
        monkeypatch.setattr(
            service, "_script_version_for_session", lambda session: {"program": {"labels": {"start": ops}}}
        )
        monkeypatch.setattr(service, "_build_pack_manifest", lambda pack_id: {"assets": {}})

    decode, apply = VNPlay_DB._decode_event, state._event_payload
    decoded = applied = 0

    def count_decode(row: Any) -> dict[str, Any]:
        nonlocal decoded
        decoded += 1
        return decode(row)

    def count_apply(event: Mapping[str, Any]) -> dict[str, Any]:
        nonlocal applied
        applied += 1
        return apply(event)

    monkeypatch.setattr(VNPlay_DB, "_decode_event", count_decode)
    monkeypatch.setattr(state, "_event_payload", count_apply)
    for turn in range(100):
        key = f"action-{turn}"
        if mode == "freeform":
            await service.submit_turn(session_id, client_scene_version=turn, input_text="Read", idempotency_key=key)
        elif mode == "scripted_choices" and turn:
            await service.choose_script_option(
                session_id, client_scene_version=turn, choice_id="read", idempotency_key=key
            )
        else:
            await service.advance_script(session_id, client_scene_version=turn, idempotency_key=key)
    # Budget per step for appends, checkpoint validation, suffix reads and the prompt.
    assert 0 < decoded <= 100 * 30
    assert applied == len(service.repo.list_events(session_id))
    _assert_replay(service, session_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("broken", ["missing", "foreign", "wrong_version", "invalid_json", "invalid_id"])
async def test_incompatible_projection_rebuilds_from_history(service: VNPlayService, broken: str) -> None:
    session_id = _session(service)
    event = service.repo.append_event(
        session_id=session_id,
        owner_user_id=42,
        event_type="scene_state_changed",
        event_payload={"location_key": "Archive", "scene_version": 0, "warnings": [{"code": "past"}]},
    )
    if broken == "missing":
        with service.repo.db.transaction() as conn:
            conn.execute("DELETE FROM vn_play_scene_state WHERE session_id = ?", (session_id,))
    else:
        event_id = event["id"]
        if broken == "foreign":
            event_id = service.repo.list_events(_session(service))[-1]["id"]
        service.repo.set_scene_state(
            session_id=session_id,
            owner_user_id=42,
            last_event_id=event_id,
            location_key="Wrong",
            scene_version=int(broken == "wrong_version"),
        )
        if broken == "invalid_json":
            with service.repo.db.transaction() as conn:
                conn.execute("UPDATE vn_play_scene_state SET warnings_json = 'bad' WHERE session_id = ?", (session_id,))
        if broken == "invalid_id":
            with service.repo.db.transaction() as conn:
                conn.execute(
                    "UPDATE vn_play_scene_state SET transcript_cursor = 'bad' WHERE session_id = ?", (session_id,)
                )
    await service.submit_turn(
        session_id,
        input_text="Read",
        client_scene_version=service.get_session(session_id).scene_version,
        idempotency_key="read",
    )
    _assert_replay(service, session_id)


@pytest.mark.asyncio
async def test_interleaved_writer_is_applied_once(service: VNPlayService, monkeypatch: pytest.MonkeyPatch) -> None:
    session_id = _session(service)
    other = VNPlay_DB.VNPlayRepository.initialized(service.repo.db)
    append = service.repo.append_event

    def append_with_interleaving(**kwargs: Any) -> dict[str, Any]:
        event = append(**kwargs)
        if kwargs["event_type"] == "turn_completed":
            other.append_event(
                session_id=session_id,
                owner_user_id=42,
                event_type="visual_directive_rejected",
                event_payload={"reason": "interleaved", "scene_version": kwargs["event_payload"]["scene_version"] + 1},
            )
        return event

    monkeypatch.setattr(service.repo, "append_event", append_with_interleaving)
    for turn in range(2):
        response = await service.submit_turn(
            session_id, input_text="Read", client_scene_version=2 * turn, idempotency_key=str(turn)
        )
        assert response.scene_version == 2 * turn + 2
        assert response.scene_version == service.get_session(session_id).scene_version
        _assert_replay(service, session_id)


@pytest.mark.asyncio
async def test_choice_preserves_unprojected_events_and_restored_branch(service: VNPlayService) -> None:
    session_id = _session(service, "story")
    event = service.repo.append_event(
        session_id=session_id,
        owner_user_id=42,
        event_type="choice_presented",
        event_payload={"choices": [{"id": "read", "text": "Read"}], "scene_version": 1},
    )
    service.repo.set_scene_state(
        session_id=session_id,
        owner_user_id=42,
        last_event_id=event["id"],
        visible_choices=event["event_payload"]["choices"],
        scene_version=1,
    )
    for version in (1, 3):
        service.repo.append_event(
            session_id=session_id,
            owner_user_id=42,
            event_type="visual_directive_applied",
            event_payload={"asset_type": "sprite", "item": {"item_id": version}, "scene_version": version},
        )
        await service.submit_turn(
            session_id, choice_id="read", client_scene_version=version, idempotency_key=str(version)
        )
        _assert_replay(service, session_id)
        if version == 1:
            service.restore_branch(
                session_id,
                branch_id=service.list_branches(session_id)[0]["id"],
                target=BRANCH_RESTORE_TARGET_CHOICE_POINT,
                client_scene_version=2,
                idempotency_key="restore",
            )
            assert service.repo.get_scene_checkpoint(session_id, owner_user_id=42) is not None
            _assert_replay(service, session_id)


@pytest.mark.asyncio
async def test_checkpoint_roundtrip_preserves_all_scene_fields_including_current_bgm(service: VNPlayService) -> None:
    """get_scene_checkpoint must decode current_bgm_json, keep it across turns, and reuse restored checkpoints (#5136)."""
    import dataclasses

    from tldw_Server_API.app.core.VN_Play.models import SceneState

    session_id = _session(service)
    bgm = {"media_ref": "theme_loop", "generated_file_id": 705}
    service.repo.append_event(
        session_id=session_id,
        owner_user_id=42,
        event_type="scene_state_changed",
        event_payload={
            "scene_version": 1,
            "current_background_item_id": 11,
            "current_depth_item_id": 12,
            "active_sprite_items": [{"item_id": 13, "slot": "center"}],
            "location_key": "Observatory",
            "mood": "calm",
            "weather": "clear",
            "time_of_day": "night",
            "visible_choices": [{"id": "observe", "text": "Observe"}],
            "active_branch_node_id": 14,
            "transcript_cursor": 15,
            "warnings": [{"code": "demo"}],
        },
    )
    event = service.repo.append_event(
        session_id=session_id,
        owner_user_id=42,
        event_type="audio_directive_applied",
        event_payload={
            "scene_version": 1,
            "directive": {"op": "play_bgm", "media_ref": "theme_loop", "generated_file_id": 705},
        },
    )
    service.repo.set_scene_state(
        session_id=session_id,
        owner_user_id=42,
        last_event_id=event["id"],
        current_background_item_id=11,
        current_depth_item_id=12,
        active_sprite_items=[{"item_id": 13, "slot": "center"}],
        current_bgm=bgm,
        location_key="Observatory",
        mood="calm",
        weather="clear",
        time_of_day="night",
        visible_choices=[{"id": "observe", "text": "Observe"}],
        active_branch_node_id=14,
        transcript_cursor=15,
        warnings=[{"code": "demo"}],
        scene_version=1,
    )
    checkpoint = service.repo.get_scene_checkpoint(session_id, owner_user_id=42)
    assert checkpoint is not None
    assert not any(key.endswith("_json") for key in checkpoint)
    expected_fields = {f.name for f in dataclasses.fields(SceneState)}
    assert expected_fields.issubset(checkpoint.keys())
    assert checkpoint["current_bgm"] == bgm

    # Boolean scene_version in a non-restore anchor at scene_version == 1 must be rejected (True != 1).
    with service.repo.db.transaction() as conn:
        conn.execute(
            "UPDATE vn_play_events SET event_payload_json = ? WHERE id = ?",
            ('{"scene_version": true}', event["id"]),
        )
    assert service.repo.get_scene_checkpoint(session_id, owner_user_id=42) is None
    with service.repo.db.transaction() as conn:
        conn.execute(
            "UPDATE vn_play_events SET event_payload_json = ? WHERE id = ?",
            (
                '{"scene_version": 1, "directive": {"op": "play_bgm", "media_ref": "theme_loop", "generated_file_id": 705}}',
                event["id"],
            ),
        )
    assert service.repo.get_scene_checkpoint(session_id, owner_user_id=42) is not None

    # Incremental turn must preserve current_bgm and match full replay.
    turn = await service.submit_turn(session_id, input_text="Look around", client_scene_version=1, idempotency_key="t1")
    assert turn.scene_version == service.get_session(session_id).scene_version
    persisted = service.repo.get_scene_state(session_id, owner_user_id=42)
    assert persisted is not None and persisted["current_bgm"] == bgm
    _assert_replay(service, session_id)

    # Complete checkpoint + restore must produce a reusable checkpoint (no forced O(N) replay).
    cp = service.create_checkpoint(session_id, label="with-bgm")
    service.restore_checkpoint(
        session_id,
        cp["id"],
        client_scene_version=turn.scene_version,
        idempotency_key="restore-bgm",
    )
    restored_cp = service.repo.get_scene_checkpoint(session_id, owner_user_id=42)
    assert restored_cp is not None and restored_cp["current_bgm"] == bgm
    _assert_replay(service, session_id)

    # Malformed and non-dict current_bgm_json must trigger checkpoint rejection and full replay recovery.
    for bad_bgm in ("{bad json", "[]"):
        with service.repo.db.transaction() as conn:
            conn.execute(
                "UPDATE vn_play_scene_state SET current_bgm_json = ? WHERE session_id = ? AND owner_user_id = ?",
                (bad_bgm, session_id, 42),
            )
        assert service.repo.get_scene_checkpoint(session_id, owner_user_id=42) is None
        rebuilt = service._advance_scene_state(session_id)
        assert rebuilt.current_bgm == bgm
        repaired = service.repo.get_scene_checkpoint(session_id, owner_user_id=42)
        assert repaired is not None and repaired["current_bgm"] == bgm

    # Soft-deleted sessions must never return a checkpoint.
    with service.repo.db.transaction() as conn:
        conn.execute("UPDATE vn_play_sessions SET deleted = 1 WHERE id = ? AND owner_user_id = ?", (session_id, 42))
    assert service.repo.get_scene_checkpoint(session_id, owner_user_id=42) is None


@pytest.mark.asyncio
async def test_partial_legacy_restore_keeps_fields_from_prior_events(service: VNPlayService) -> None:
    session_id = _session(service)
    event = service.repo.append_event(
        session_id=session_id,
        owner_user_id=42,
        event_type="scene_state_changed",
        event_payload={"scene_version": 0, "weather": "rain", "warnings": [{"code": "past"}]},
    )
    checkpoint = service.repo.create_checkpoint(
        session_id=session_id,
        owner_user_id=42,
        label="legacy",
        event_id=event["id"],
        scene_version=0,
        scene_state_snapshot={"location_key": "Archive"},
    )
    service.restore_checkpoint(session_id, checkpoint["id"], client_scene_version=0, idempotency_key="restore")
    await service.submit_turn(session_id, input_text="Read", client_scene_version=1, idempotency_key="read")
    _assert_replay(service, session_id)


@given(
    st.lists(
        st.sampled_from(
            [
                {"event_type": "choice_presented", "event_payload": {"choices": [{"id": "read"}]}},
                {"event_type": "choice_selected", "event_payload": {"branch_node_id": 1}},
                {
                    "event_type": "visual_directive_applied",
                    "event_payload": {"asset_type": "sprite", "item": {"item_id": 5}},
                },
                {"event_type": "turn_failed", "event_payload": {"code": "failed"}},
                {"event_type": "scene_state_changed", "event_payload": {"weather": "rain", "scene_version": 3}},
                {"event_type": "session_restored", "event_payload": {"scene_state_snapshot": {"warnings": []}}},
            ]
        ),
        max_size=20,
    ),
    st.integers(min_value=0, max_value=20),
)
def test_checkpoint_replay_matches_full_replay_without_mutating_snapshot(
    events: list[dict[str, Any]], split: int
) -> None:
    prefix = state.derive_scene_state(events[:split])
    snapshot = asdict(prefix)
    assert state.derive_scene_state(events[split:], checkpoint=snapshot) == state.derive_scene_state(events)
    assert snapshot == asdict(prefix)
