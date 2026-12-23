import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from threading import Barrier

import pytest

from tldw_Server_API.app.core.Persona.session_manager import PlanConfirmationError, SessionManager

pytestmark = pytest.mark.unit


def test_session_manager_plan_roundtrip_and_consume():
    manager = SessionManager()
    manager.put_plan(
        session_id="sess_1",
        user_id="user_1",
        persona_id="research_assistant",
        plan_id="plan_1",
        steps=[
            {"idx": 1, "tool": "summarize", "args": {}},
            {"idx": 0, "tool": "rag_search", "args": {"query": "hello"}},
        ],
    )

    pending = manager.get_plan(session_id="sess_1", plan_id="plan_1", user_id="user_1")
    assert pending is not None
    assert [step.idx for step in pending.steps] == [0, 1]

    consumed = manager.get_plan(
        session_id="sess_1",
        plan_id="plan_1",
        user_id="user_1",
        consume=True,
    )
    assert consumed is not None
    assert manager.get_plan(session_id="sess_1", plan_id="plan_1", user_id="user_1") is None


def test_session_manager_plan_lookup_rejects_session_or_user_mismatch():
    manager = SessionManager()
    manager.put_plan(
        session_id="sess_1",
        user_id="user_1",
        persona_id="research_assistant",
        plan_id="plan_1",
        steps=[{"idx": 0, "tool": "rag_search", "args": {"query": "hello"}}],
    )

    assert manager.get_plan(session_id="sess_2", plan_id="plan_1", user_id="user_1") is None
    assert manager.get_plan(session_id="sess_1", plan_id="plan_1", user_id="user_2") is None


@pytest.mark.parametrize("max_sessions_per_user", [1, 200])
def test_session_manager_rejects_resume_session_owner_mismatch(max_sessions_per_user):
    manager = SessionManager(max_sessions_per_user=max_sessions_per_user)
    _ = manager.create(user_id="user_1", persona_id="research_assistant", resume_session_id="sess_1")

    with pytest.raises(ValueError, match="ownership mismatch"):
        manager.create(user_id="user_2", persona_id="research_assistant", resume_session_id="sess_1")


@pytest.mark.parametrize("max_sessions_per_user", [1, 200])
def test_session_manager_rejects_resume_session_persona_mismatch(max_sessions_per_user):
    manager = SessionManager(max_sessions_per_user=max_sessions_per_user)
    _ = manager.create(user_id="user_1", persona_id="research_assistant", resume_session_id="sess_1")

    with pytest.raises(ValueError, match="persona mismatch"):
        manager.create(user_id="user_1", persona_id="writer_assistant", resume_session_id="sess_1")


def test_session_manager_clear_plans():
    manager = SessionManager()
    manager.put_plan(
        session_id="sess_clear",
        user_id="user_1",
        persona_id="research_assistant",
        plan_id="plan_1",
        steps=[{"idx": 0, "tool": "rag_search", "args": {"query": "hello"}}],
    )
    manager.put_plan(
        session_id="sess_clear",
        user_id="user_1",
        persona_id="research_assistant",
        plan_id="plan_2",
        steps=[{"idx": 0, "tool": "summarize", "args": {}}],
    )

    cleared = manager.clear_plans(session_id="sess_clear", user_id="user_1")
    assert cleared == 2
    assert manager.get_plan(session_id="sess_clear", plan_id="plan_1", user_id="user_1") is None
    assert manager.get_plan(session_id="sess_clear", plan_id="plan_2", user_id="user_1") is None


def test_session_manager_turn_append_and_list_limit():
    manager = SessionManager()
    manager.append_turn(
        session_id="sess_turns",
        user_id="user_1",
        persona_id="research_assistant",
        role="user",
        content="hello",
        turn_type="user_message",
    )
    manager.append_turn(
        session_id="sess_turns",
        user_id="user_1",
        persona_id="research_assistant",
        role="assistant",
        content="hi there",
        turn_type="assistant_delta",
    )

    turns = manager.list_turns(session_id="sess_turns", user_id="user_1")
    assert len(turns) == 2
    assert turns[0]["role"] == "user"
    assert turns[1]["role"] == "assistant"

    limited = manager.list_turns(session_id="sess_turns", user_id="user_1", limit=1)
    assert len(limited) == 1
    assert limited[0]["role"] == "assistant"


def test_session_manager_list_sessions_and_snapshot():
    manager = SessionManager()
    manager.append_turn(
        session_id="sess_1",
        user_id="user_1",
        persona_id="research_assistant",
        role="user",
        content="hello",
        turn_type="user_message",
    )
    manager.append_turn(
        session_id="sess_2",
        user_id="user_1",
        persona_id="research_assistant",
        role="user",
        content="another",
        turn_type="user_message",
    )
    manager.append_turn(
        session_id="sess_3",
        user_id="user_2",
        persona_id="research_assistant",
        role="user",
        content="foreign",
        turn_type="user_message",
    )

    listed = manager.list_sessions(user_id="user_1")
    assert len(listed) == 2
    assert all(item["session_id"] in {"sess_1", "sess_2"} for item in listed)
    assert all(item["turn_count"] == 1 for item in listed)

    snapshot = manager.get_session_snapshot(session_id="sess_1", user_id="user_1", limit_turns=10)
    assert snapshot is not None
    assert snapshot["session_id"] == "sess_1"
    assert snapshot["turn_count"] == 1
    assert len(snapshot["turns"]) == 1

    assert manager.get_session_snapshot(session_id="sess_1", user_id="user_2") is None


def test_session_manager_preferences_roundtrip():
    manager = SessionManager()
    _ = manager.create(user_id="user_1", persona_id="research_assistant", resume_session_id="sess_prefs")

    updated = manager.update_preferences(
        session_id="sess_prefs",
        user_id="user_1",
        preferences={"use_memory_context": False, "memory_top_k": 2},
    )
    assert updated["use_memory_context"] is False
    assert updated["memory_top_k"] == 2

    prefs = manager.get_preferences(session_id="sess_prefs", user_id="user_1")
    assert prefs["use_memory_context"] is False
    assert prefs["memory_top_k"] == 2

    with pytest.raises(ValueError, match="ownership mismatch"):
        manager.update_preferences(
            session_id="sess_prefs",
            user_id="user_2",
            preferences={"use_memory_context": True},
        )


def test_session_manager_turn_cap_applies_oldest_trim():
    manager = SessionManager(max_turns_per_session=2)
    manager.append_turn(
        session_id="sess_turn_cap",
        user_id="user_1",
        persona_id="research_assistant",
        role="user",
        content="first",
        turn_type="user_message",
    )
    manager.append_turn(
        session_id="sess_turn_cap",
        user_id="user_1",
        persona_id="research_assistant",
        role="assistant",
        content="second",
        turn_type="assistant_delta",
    )
    manager.append_turn(
        session_id="sess_turn_cap",
        user_id="user_1",
        persona_id="research_assistant",
        role="assistant",
        content="third",
        turn_type="assistant_delta",
    )

    turns = manager.list_turns(session_id="sess_turn_cap", user_id="user_1")
    assert len(turns) == 2
    assert [turn["content"] for turn in turns] == ["second", "third"]


def test_session_manager_pending_plan_cap_evicts_oldest():
    manager = SessionManager(max_pending_plans_per_session=1)
    manager.put_plan(
        session_id="sess_plan_cap",
        user_id="user_1",
        persona_id="research_assistant",
        plan_id="plan_1",
        steps=[{"idx": 0, "tool": "rag_search", "args": {"query": "one"}}],
    )
    manager.put_plan(
        session_id="sess_plan_cap",
        user_id="user_1",
        persona_id="research_assistant",
        plan_id="plan_2",
        steps=[{"idx": 0, "tool": "summarize", "args": {}}],
    )

    assert manager.get_plan(session_id="sess_plan_cap", plan_id="plan_1", user_id="user_1") is None
    assert manager.get_plan(session_id="sess_plan_cap", plan_id="plan_2", user_id="user_1") is not None


def test_session_manager_prunes_expired_sessions_on_access():
    manager = SessionManager(session_ttl_seconds=1)
    manager.create(user_id="user_1", persona_id="research_assistant", resume_session_id="sess_ttl")
    manager._sessions["sess_ttl"].updated_at = datetime.now(timezone.utc) - timedelta(seconds=5)  # noqa: SLF001

    assert manager.get("sess_ttl") is None


@pytest.fixture
def session_clock(monkeypatch):
    now = [datetime(2026, 1, 1, tzinfo=timezone.utc)]

    class ControlledDatetime:
        @staticmethod
        def now(tz):
            return now[0]

    monkeypatch.setattr("tldw_Server_API.app.core.Persona.session_manager.datetime", ControlledDatetime)
    return now


@pytest.mark.parametrize("clock_step", [0, -1, 1], ids=["frozen", "backward", "increasing"])
@pytest.mark.parametrize("cap", [1, 2])
@pytest.mark.parametrize("resume_session_id", [None, "requested"])
def test_session_cap_retains_created_session_under_clock_boundaries(session_clock, clock_step, cap, resume_session_id):
    manager = SessionManager(max_sessions_per_user=cap)
    other = manager.create("other", "persona")
    existing = [manager.create("owner", "persona") for _ in range(cap)]
    session_clock[0] += timedelta(seconds=clock_step)

    created = manager.create("owner", "persona", resume_session_id, persisted=True)

    assert manager.get(created.session_id) is created
    assert created.persisted
    assert len(manager.list_sessions(user_id="owner")) == cap
    assert manager.get(other.session_id) is other
    evicted = [session for session in existing if manager.get(session.session_id) is None]
    assert len(evicted) == 1
    assert not manager.publish_transcript(
        user_id="owner",
        snapshot={
            "session_id": evicted[0].session_id,
            "persona_id": "persona",
            "revision": 1,
            "turns": [manager.prepare_turn(role="assistant", content="Late")],
        },
    )
    assert manager.get(evicted[0].session_id) is None


def test_session_cap_preserves_recently_resumed_existing_session(session_clock):
    manager = SessionManager(max_sessions_per_user=2)
    first = manager.create("owner", "persona", "first")
    session_clock[0] += timedelta(seconds=1)
    second = manager.create("owner", "persona", "second")
    session_clock[0] += timedelta(seconds=1)
    assert manager.create("owner", "persona", "first", persisted=True) is first
    session_clock[0] += timedelta(seconds=1)

    third = manager.create("owner", "persona", "third")

    assert manager.get(first.session_id) is first
    assert first.persisted
    assert manager.get(second.session_id) is None
    assert manager.get(third.session_id) is third


def test_session_cap_replacement_rejects_old_preflight_identity_with_frozen_clock(session_clock):
    manager = SessionManager(max_sessions_per_user=1)
    original = manager.create("owner", "persona", "reviewed")
    manager.put_plan(
        session_id="reviewed", user_id="owner", persona_id="persona", plan_id="plan",
        steps=[{"idx": 0, "tool": "rag_search"}],
    )
    manager.create("owner", "persona", "replacement")
    recreated = manager.create("owner", "persona", "reviewed")

    assert recreated is not original
    assert manager.get("reviewed") is recreated
    assert manager.get("replacement") is None
    assert manager.get_plan(session_id="reviewed", plan_id="plan", user_id="owner") is None
    assert not manager.admit_tool_session(original, user_id="owner", persona_id="persona", persisted=False)


def test_session_manager_applies_payload_caps_with_truncation_markers():
    manager = SessionManager(
        max_turn_content_chars=32,
        max_turn_metadata_chars=48,
    )
    manager.append_turn(
        session_id="sess_retention_caps",
        user_id="user_1",
        persona_id="research_assistant",
        role="tool",
        content="secret-value-" + ("x" * 200),
        turn_type="tool_result",
        metadata={
            "api_key": "super-secret-token-value",
            "blob": "y" * 400,
            "nested": {"child": "z" * 100},
        },
    )

    turns = manager.list_turns(session_id="sess_retention_caps", user_id="user_1")
    assert len(turns) == 1
    turn = turns[0]
    assert len(turn["content"]) <= 32
    assert turn["content"].endswith("[truncated]")

    metadata = turn["metadata"]
    assert metadata.get("_truncated") is True
    assert metadata.get("original_char_count", 0) > 48
    serialized_metadata = json.dumps(metadata, ensure_ascii=True, sort_keys=True)
    assert "super-secret-token-value" not in serialized_metadata

    retention = metadata.get("_retention") or {}
    assert retention.get("content_truncated") is True
    assert retention.get("metadata_truncated") is True


def test_latest_pending_plan_snapshot_is_owned_detached_and_non_consuming():
    manager = SessionManager()
    for plan_id in ("old", "latest"):
        manager.put_plan(
            session_id="s",
            user_id="u",
            persona_id="p",
            plan_id=plan_id,
            steps=[{"idx": 0, "tool": "rag_search", "args": {"query": plan_id}}],
        )
    snapshot = manager.get_latest_plan_snapshot(session_id="s", user_id="u", persona_id="p")
    assert snapshot["plan_id"] == "latest"
    assert snapshot["steps"][0]["args"] == {"query": "latest"}
    assert "policy" not in snapshot["steps"][0]
    snapshot["steps"][0]["args"]["query"] = "mutated"
    assert manager.get_plan(session_id="s", user_id="u", plan_id="latest").steps[0].args == {"query": "latest"}
    assert manager.get_latest_plan_snapshot(session_id="s", user_id="other", persona_id="p") is None
    assert manager.get_latest_plan_snapshot(session_id="s", user_id="u", persona_id="other") is None
    manager.get_plan(session_id="s", user_id="u", plan_id="latest", consume=True)
    assert manager.get_latest_plan_snapshot(session_id="s", user_id="u", persona_id="p")["plan_id"] == "old"


def test_latest_pending_plan_read_does_not_revive_expired_runtime():
    manager = SessionManager(session_ttl_seconds=1)
    manager.put_plan(
        session_id="s", user_id="u", persona_id="p", plan_id="plan", steps=[{"idx": 0, "tool": "rag_search"}]
    )
    manager.get("s").updated_at = datetime.now(timezone.utc) - timedelta(seconds=2)
    assert manager.get_latest_plan_snapshot(session_id="s", user_id="u", persona_id="p") is None
    assert manager.get("s") is None


@pytest.mark.parametrize(
    "steps",
    [
        [{"idx": i, "tool": "rag_search"} for i in range(101)],
        [{"idx": 0, "tool": "rag_search", "args": {"query": "x" * 65536}}],
    ],
)
def test_latest_pending_plan_projection_omits_oversized_plan_without_consuming(steps):
    manager = SessionManager()
    manager.put_plan(session_id="s", user_id="u", persona_id="p", plan_id="plan", steps=steps)
    assert manager.get_latest_plan_snapshot(session_id="s", user_id="u", persona_id="p") is None
    assert manager.get_plan(session_id="s", user_id="u", plan_id="plan") is not None


@pytest.fixture
def confirmation_plan():
    manager = SessionManager()
    pending = manager.put_plan(
        session_id="confirmation-session",
        user_id="owner",
        persona_id="research_assistant",
        plan_id="confirmation-plan",
        steps=[{"idx": 0, "tool": "rag_search", "args": {}}],
        requires_persisted_session=True,
    )
    return manager, pending


@pytest.mark.parametrize(
    "user_id,session_exists,session_terminal,reason",
    [
        ("other", True, False, "PLAN_NOT_FOUND"),
        ("owner", True, True, "SESSION_TERMINAL"),
        ("owner", False, False, "SESSION_NOT_FOUND"),
    ],
)
def test_confirmation_rejects_without_consuming(confirmation_plan, user_id, session_exists, session_terminal, reason):
    manager, pending = confirmation_plan
    with pytest.raises(PlanConfirmationError) as error:
        manager.consume_plan_for_confirmation(
            session_id=pending.session_id,
            plan_id=pending.plan_id,
            user_id=user_id,
            session_exists=session_exists,
            session_terminal=session_terminal,
        )
    assert error.value.reason_code == reason
    assert manager.get_plan(session_id=pending.session_id, plan_id=pending.plan_id, user_id="owner") is pending


def test_confirmation_prunes_expired_plan(confirmation_plan):
    manager, pending = confirmation_plan
    manager._sessions[pending.session_id].updated_at = datetime.now(timezone.utc) - timedelta(days=2)
    with pytest.raises(PlanConfirmationError) as error:
        manager.consume_plan_for_confirmation(
            session_id=pending.session_id,
            plan_id=pending.plan_id,
            user_id="owner",
            session_exists=True,
            session_terminal=False,
        )
    assert error.value.reason_code == "PLAN_NOT_FOUND"


def test_confirmation_preserves_runtime_only_sessions():
    manager = SessionManager()
    pending = manager.put_plan(
        session_id="legacy",
        user_id="owner",
        persona_id="research_assistant",
        plan_id="plan",
        steps=[{"idx": 0, "tool": "rag_search"}],
        requires_persisted_session=False,
    )
    assert (
        manager.consume_plan_for_confirmation(
            session_id=pending.session_id,
            plan_id=pending.plan_id,
            user_id="owner",
            session_exists=False,
            session_terminal=False,
        )
        is pending
    )


def test_concurrent_confirmations_consume_exactly_once(confirmation_plan):
    manager, pending = confirmation_plan
    start = Barrier(2)

    def confirm():
        start.wait(timeout=5)
        try:
            return manager.consume_plan_for_confirmation(
                session_id=pending.session_id,
                plan_id=pending.plan_id,
                user_id="owner",
                session_exists=True,
                session_terminal=False,
            )
        except PlanConfirmationError as error:
            return error.reason_code

    with ThreadPoolExecutor(max_workers=2) as executor:
        outcomes = list(executor.map(lambda _: confirm(), range(2)))
    assert sum(item is pending for item in outcomes) == 1
    assert outcomes.count("PLAN_NOT_FOUND") == 1
    assert manager.get_plan(session_id=pending.session_id, plan_id=pending.plan_id, user_id="owner") is None


@pytest.mark.parametrize("plan_before_saved", [True, False])
def test_confirmation_never_downgrades_a_materialized_session(plan_before_saved):
    manager = SessionManager()
    manager.create("owner", "research_assistant", "promoted")
    if not plan_before_saved:
        manager.create("owner", "research_assistant", "promoted", persisted=True)
    pending = manager.put_plan(
        session_id="promoted",
        user_id="owner",
        persona_id="research_assistant",
        plan_id="plan",
        steps=[{"idx": 0, "tool": "rag_search"}],
        requires_persisted_session=False,
    )
    if plan_before_saved:
        manager.create("owner", "research_assistant", "promoted", persisted=True)
    with pytest.raises(PlanConfirmationError) as error:
        manager.consume_plan_for_confirmation(
            session_id="promoted", plan_id="plan", user_id="owner", session_exists=False, session_terminal=False
        )
    assert error.value.reason_code == "SESSION_NOT_FOUND"  # nosec B101
    assert manager.get_plan(session_id="promoted", plan_id="plan", user_id="owner") is pending  # nosec B101


def test_retry_approval_is_consumed_exactly_once_and_not_revived_by_another_store():
    manager = SessionManager()
    manager.create("owner", "persona", "legacy")
    approval = {"args": {"query": "reviewed"}}
    manager.put_retry_approval(session_id="legacy", user_id="owner", key="first", approval=approval)
    start = Barrier(2)

    def consume():
        start.wait(timeout=5)
        return manager.consume_retry_approval(session_id="legacy", user_id="owner", key="first", session_exists=False)

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: consume(), range(2)))
    assert outcomes.count(approval) == 1 and outcomes.count(None) == 1  # nosec B101
    manager.put_retry_approval(session_id="legacy", user_id="owner", key="second", approval={"args": {}})
    assert set(manager.get_preferences(session_id="legacy", user_id="owner")["pending_retry_approvals"]) == {"second"}  # nosec B101


def test_retry_approval_promotion_refusal_preserves_entry_and_owner_boundary():
    manager = SessionManager()
    manager.create("owner", "persona", "promoted")
    approval = {"args": {"query": "reviewed"}}
    manager.put_retry_approval(session_id="promoted", user_id="owner", key="key", approval=approval)
    assert (
        manager.consume_retry_approval(session_id="promoted", user_id="foreign", key="key", session_exists=False)
        is None
    )  # nosec B101
    manager.create("owner", "persona", "promoted", persisted=True)
    with pytest.raises(PlanConfirmationError, match="unavailable"):
        manager.consume_retry_approval(session_id="promoted", user_id="owner", key="key", session_exists=False)
    assert manager.get_preferences(session_id="promoted", user_id="owner")["pending_retry_approvals"]["key"] == approval  # nosec B101


def test_active_turns_and_snapshots_do_not_compare_all_session_timestamps(session_clock):
    class CountedTime(datetime):
        comparisons = 0

        def __lt__(self, other):
            type(self).comparisons += 1
            return super().__lt__(other)

    session_clock[0] = CountedTime(2026, 1, 1, tzinfo=timezone.utc)
    manager = SessionManager()
    for index in range(1000):
        manager.create(f"owner-{index}", "persona", f"s-{index}")

    CountedTime.comparisons = 0
    for index in range(12):
        session_clock[0] += timedelta(seconds=1)
        turn = manager.append_turn(
            session_id="s-0", user_id="owner-0", persona_id="persona", role="user", content=str(index)
        )
        snapshot = manager.get_session_snapshot(session_id="s-0", user_id="owner-0", limit_turns=1)
        assert snapshot["turns"] == [turn]
        assert snapshot["turn_count"] == index + 1
    assert CountedTime.comparisons < 1000


def test_idle_sessions_expire_after_ttl_and_reads_do_not_renew(session_clock):
    manager = SessionManager(session_ttl_seconds=10)
    idle = manager.create("u", "p", "idle")
    manager.create("u", "p", "active")
    session_clock[0] += timedelta(seconds=4)
    manager.update_preferences(session_id="active", user_id="u", preferences={"lang": "fr"})
    session_clock[0] += timedelta(seconds=6)
    assert manager.get_session_snapshot(session_id="idle", user_id="u")["turn_count"] == 0
    session_clock[0] += timedelta(microseconds=1)
    assert manager.get_preferences(session_id="active", user_id="u")["lang"] == "fr"
    assert idle.session_id not in manager._sessions
    assert manager.get_session_snapshot(session_id="idle", user_id="u") is None
    session_clock[0] += timedelta(seconds=4)
    assert manager.get("active") is None
    assert manager.list_sessions(user_id="u") == []


def test_expiry_index_stays_bounded_across_touches_and_replacements(session_clock):
    manager = SessionManager(session_ttl_seconds=60, max_sessions_per_user=1)
    manager.create("u", "p", "s")
    for index in range(2000):
        session_clock[0] += timedelta(milliseconds=1)
        manager.create("u", "p", "s")
        manager.create("other", "p", str(index % 2))
    assert len(manager._sessions) == 2
    assert len(manager._expiry_heap) <= 2 * len(manager._sessions)
    session_clock[0] += timedelta(seconds=59)
    assert manager.get("s") is not None
    assert manager.get("1") is not None
    session_clock[0] += timedelta(seconds=2)
    assert manager.get("s") is None
    assert not manager._sessions
    assert not manager._expiry_heap


@pytest.mark.parametrize("limit", [32, 48, 4096])
@pytest.mark.parametrize("unit", ["x", "😀", '"', "\x00", "\\"])
def test_metadata_summary_budgets_escaped_keys_and_keeps_counts(limit, unit):
    manager = SessionManager(max_turn_metadata_chars=limit, max_turn_content_chars=16)
    payload = {"a": "value-secret", **{f"long-{i}-{unit * (limit * 2)}": i for i in range(40)}}
    manager.append_turn(session_id="s", user_id="u", persona_id="p", role="tool", content="c" * 100, metadata=payload)
    saved = manager.get_session_snapshot(session_id="s", user_id="u")["turns"][0]["metadata"]
    serialized = json.dumps(saved, ensure_ascii=True, sort_keys=True)
    assert len(serialized) <= limit + 512
    assert "value-secret" not in serialized
    assert "long-" not in serialized
    assert saved["key_count"] == len(payload)
    assert saved["retained_keys"] == ["a"]
    assert saved["retained_key_count"] == 1
    assert saved["original_char_count"] == len(json.dumps(payload, ensure_ascii=True, sort_keys=True))
    assert saved["_retention"]["content_truncated"] is True
    assert saved["_retention"]["metadata_truncated"] is True


def test_summary_key_list_budget_is_cumulative_and_ordinary_metadata_is_unchanged():
    manager = SessionManager(max_turn_metadata_chars=64)
    payload = {f"😀-{idx}": True for idx in range(50)}
    summary = manager.prepare_turn(role="user", content="ok", metadata=payload)["metadata"]
    assert 0 < summary["retained_key_count"] < 32
    assert len(json.dumps(summary["retained_keys"], ensure_ascii=True)) <= 64
    ordinary = {"label": "😀", "nested": {"text": "small"}}
    assert manager.prepare_turn(role="user", content="ok", metadata=ordinary)["metadata"] == ordinary


def test_owner_listing_rechecks_mutable_activity_and_discards_expired_session(session_clock):
    manager = SessionManager(session_ttl_seconds=10)
    idle = manager.create("u", "p", "idle")
    active = manager.create("u", "p", "active")
    manager.create("other", "p", "private")
    idle.updated_at = session_clock[0] - timedelta(seconds=11)
    assert [row["session_id"] for row in manager.list_sessions(user_id="u")] == [active.session_id]
    assert idle.session_id not in manager._sessions


def test_clock_rollback_moves_expiry_earlier_without_reclaiming_other_sessions(session_clock):
    manager = SessionManager(session_ttl_seconds=10)
    original = manager.create("u", "p", "original")
    manager.create("u", "p", "adjusted")
    session_clock[0] -= timedelta(seconds=5)
    manager.update_preferences(session_id="adjusted", user_id="u", preferences={"lang": "fr"})
    session_clock[0] += timedelta(seconds=11)
    assert manager.get("original") is original
    assert "adjusted" not in manager._sessions
