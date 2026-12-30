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


@pytest.fixture
def loop_store(tmp_path, monkeypatch):
    from tldw_Server_API.app.core.Chat.chat_loop_store import ChatLoopStore

    monkeypatch.setenv("USER_DB_BASE_DIR", str(tmp_path))
    return ChatLoopStore


@pytest.mark.unit
def test_expiry_removes_owner_and_events_and_cannot_be_revived(loop_store) -> None:
    import sqlite3
    from contextlib import closing

    now = 10
    store = loop_store("13", clock=lambda: now, ttl_seconds=10)
    store.append("run", "run_started", {})
    now = 19
    assert store.list_after("run", 0)
    now = 20
    assert store.list_after("run", 0) is None
    with closing(sqlite3.connect(store.path)) as conn:
        assert conn.execute("SELECT count(*) FROM chat_loop_runs").fetchone()[0] == 0
        assert conn.execute("SELECT count(*) FROM chat_loop_events").fetchone()[0] == 0
    assert store.append("run", "run_cancelled", {}) is None
    store.append("next", "run_started", {})
    now = 30
    assert store.append("next", "run_cancelled", {}) is None


@pytest.mark.unit
def test_bounded_history_preserves_sequences_and_evicts_old_runs(loop_store) -> None:
    now = 1
    store = loop_store("13", clock=lambda: now, max_runs=2, max_events=3)
    for name in ("old", "current", "new"):
        store.append(name, "run_started", {})
        now += 1
    assert store.list_after("old", 0) is None
    assert store.list_after("current", 0)
    for i in range(5):
        store.append("new", "llm_chunk", {"i": i})
    assert [event.seq for event in store.list_after("new", 0)] == [4, 5, 6]


@pytest.mark.unit
def test_cursor_reads_one_indexed_page_of_large_history(loop_store, monkeypatch) -> None:
    from tldw_Server_API.app.core.DB_Management import sqlite_policy

    store = loop_store("13", page_size=3)
    store.append("run", "run_started", {})
    for i in range(1000):
        store.append("run", "llm_chunk", {"i": i})

    # Bound SQLite VM work too. A full scan or unbounded materialization exceeds
    # this budget even if the caller slices the result down to three events.
    original = sqlite_policy.open_versioned_sqlite_connection

    def limited_connection(*args, **kwargs):
        conn = original(*args, **kwargs)
        conn.set_progress_handler(lambda: 1, 500)
        return conn

    monkeypatch.setattr(sqlite_policy, "open_versioned_sqlite_connection", limited_connection)
    assert [event.seq for event in store.list_after("run", 0)] == [1, 2, 3]
    assert [event.seq for event in store.list_after("run", 994)] == [995, 996, 997]
    assert store.list_after("run", 1001) == []


@pytest.mark.unit
def test_independent_writers_allocate_unique_consecutive_sequences(loop_store) -> None:
    from concurrent.futures import ThreadPoolExecutor

    store = loop_store("13")
    store.append("run", "run_started", {})

    def write(i: int) -> int:
        return loop_store("13").append("run", "llm_chunk", {"i": i}).seq

    with ThreadPoolExecutor(max_workers=4) as executor:
        assert sorted(executor.map(write, range(20))) == list(range(2, 22))
    assert [item.seq for item in store.list_after("run", 0)] == list(range(1, 22))


@pytest.mark.unit
def test_duplicate_start_at_capacity_does_not_replace_live_history(loop_store) -> None:
    import sqlite3

    store = loop_store("13", max_runs=1)
    store.append("same", "run_started", {"messages_count": 3})
    with pytest.raises(sqlite3.IntegrityError):
        store.append("same", "run_started", {"messages_count": 5})
    assert store.list_after("same", 0)[0].data == {"messages_count": 3}


@pytest.mark.unit
def test_missing_run_probes_do_not_create_db_and_negative_seq_clamps(loop_store) -> None:
    store = loop_store("77")
    assert not store.path.exists()
    assert store.list_after("missing", 0) is None
    assert store.append("missing", "run_cancelled", {}) is None
    assert not store.path.exists()

    store.append("live", "run_started", {})
    assert [e.seq for e in store.list_after("live", -(2**80))] == [1]
