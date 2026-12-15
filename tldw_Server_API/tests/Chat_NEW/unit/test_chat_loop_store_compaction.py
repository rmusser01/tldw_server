"""Unit tests for chat loop store compaction/replay behavior."""

from __future__ import annotations

import pytest

from tldw_Server_API.app.core.Chat.chat_loop_store import InMemoryChatLoopStore


@pytest.mark.unit
def test_loop_store_compaction_retains_checkpoint_and_tail() -> None:
    store = InMemoryChatLoopStore()
    for i in range(1000):
        store.append("run_1", "llm_chunk", {"i": i})

    checkpoint = store.compact("run_1", keep_tail=100)
    assert checkpoint is not None
    assert checkpoint.last_seq >= 1000
    assert checkpoint.checkpoint_seq >= 900

    rebuilt = store.replay("run_1")
    assert rebuilt is not None
    assert rebuilt.last_seq >= 1000
    assert len(rebuilt.tail_events) == 100


@pytest.mark.unit
def test_loop_store_append_after_compaction_keeps_monotonic_seq() -> None:
    store = InMemoryChatLoopStore()
    for i in range(8):
        store.append("run_2", "llm_chunk", {"i": i})
    store.compact("run_2", keep_tail=3)

    event = store.append("run_2", "run_complete", {})
    assert event.seq == 9


@pytest.mark.unit
def test_pending_and_resolved_approvals_survive_event_compaction():
    store = InMemoryChatLoopStore()
    store.append("run_3", "run_started", {})
    store.append("run_3", "approval_required", {"approval_id": "a"})
    store.append("run_3", "llm_chunk", {"text": "before"})
    store.compact("run_3", keep_tail=1)
    assert store.resolve_approval("run_3", "a", "reject")
    store.append("run_3", "llm_chunk", {"text": "after"})
    store.compact("run_3", keep_tail=1)
    assert store.resolve_approval("run_3", "a", "reject")
    assert not store.resolve_approval("run_3", "a", "approve")
    assert not store.list_after("run_3", 5)


@pytest.mark.unit
def test_runner_resolution_cannot_be_reversed_via_action_after_compaction():
    store = InMemoryChatLoopStore()
    store.append("run_4", "run_started", {})
    store.append("run_4", "approval_required", {"approval_id": "a"})
    store.append("run_4", "approval_resolved", {"approval_id": "a", "decision": "approve"})
    store.append("run_4", "llm_chunk", {"text": "approved"})
    store.compact("run_4", keep_tail=1)
    assert not store.resolve_approval("run_4", "a", "reject")
    assert store.resolve_approval("run_4", "a", "approve")
    assert not store.list_after("run_4", 4)


@pytest.mark.unit
def test_ended_run_rejects_late_events():
    store = InMemoryChatLoopStore()
    store.append("run_5", "run_started", {})
    store.cancel("run_5")
    with pytest.raises(ValueError, match="run already ended"):
        store.append("run_5", "llm_chunk", {"text": "late"})
