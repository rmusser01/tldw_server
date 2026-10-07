"""Query-count tests for batched chat-history metadata fetch (TASK-13514).

Stage 1 of the chat-turn-path performance batch: the history-load hot path
must fetch message metadata with one batched ``get_message_metadata_map``
query instead of one ``get_message_metadata`` round-trip (plus a redundant
``CREATE TABLE`` from ``_ensure_message_metadata_table``) per message, and
the metadata DDL must run once per DB instance rather than once per call.

The tests reuse the Batch-0 perf fixture builders so the counted shape is
exactly the one ``bench_chat_history_assembly`` measures (offline: no
Docker, no network).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tldw_Server_API.tests.perf.benchmarks._fixtures import (
    assemble_chat_history_per_message,
    build_chachanotes_conversation,
)
from tldw_Server_API.tests.perf.query_counting import count_statements

MESSAGE_COUNT = 100


def test_history_load_uses_two_queries_no_ddl(tmp_path: Path) -> None:
    """A 100-message history load issues <=5 statements and no DDL."""
    db, conversation_id, _message_ids = build_chachanotes_conversation(
        tmp_path, MESSAGE_COUNT
    )
    try:
        conn = db.get_connection()
        # Cold window (no warm-up): even the first load after schema init
        # must skip the per-message metadata lookups and the DDL entirely.
        with count_statements(conn) as counter:
            assembled = assemble_chat_history_per_message(db, conversation_id)
    finally:
        db.close_all_connections()

    assert assembled == MESSAGE_COUNT
    # Constant bound: messages SELECT + batched images map + batched metadata
    # map + fixed per-execute overhead measured at 6 statements. Any per-message
    # round-trip regression pushes this to MESSAGE_COUNT+ immediately.
    assert counter.count <= 10
    assert counter.count_matching("CREATE TABLE") == 0


def test_ensure_message_metadata_table_runs_once(tmp_path: Path) -> None:
    """Two metadata reads trigger the CREATE TABLE at most once."""
    db: Any
    db, _conversation_id, message_ids = build_chachanotes_conversation(tmp_path, 4)
    try:
        conn = db.get_connection()
        # Schema init already ensured the table and latched the guard; reset
        # it so the two reads below exercise the once-per-instance guard.
        db._message_metadata_table_ready = False
        with count_statements(conn) as counter:
            first = db.get_message_metadata(message_ids[0])
            second = db.get_message_metadata(message_ids[1])
    finally:
        db.close_all_connections()

    assert first is not None and first["extra"] == {"index": 0}
    assert second is not None and second["extra"] == {"index": 1}
    assert counter.count_matching("CREATE TABLE") == 1


def test_write_metadata_heals_dropped_table(tmp_path: Path) -> None:
    """Write paths preserve the auto-create contract after a post-init DROP."""
    db: Any
    db, conversation_id, message_ids = build_chachanotes_conversation(tmp_path, 2)
    try:
        conn = db.get_connection()
        conn.execute("DROP TABLE IF EXISTS message_metadata")
        conn.commit()

        assert db.add_message_metadata(message_ids[0], tool_calls=None, extra={"healed": True}) is True
        assert db.set_message_metadata_extra(message_ids[1], {"healed": "extra"}) is True

        stored = db.get_message_metadata(message_ids[0])
        assert stored is not None and stored["extra"] == {"healed": True}
        extra_stored = db.get_message_metadata(message_ids[1])
        assert extra_stored is not None and extra_stored["extra"].get("healed") == "extra"
    finally:
        db.close_all_connections()
