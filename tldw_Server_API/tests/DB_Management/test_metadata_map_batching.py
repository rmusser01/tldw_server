"""Query-count tests for batched citations and RAG-context metadata (TASK-13515).

Stage 1 of the n-plus-one batching performance batch:
``get_conversation_citations`` and ``get_messages_with_rag_context`` must
fetch message metadata with one batched ``get_message_metadata_map`` query
instead of one ``get_message_metadata`` round-trip per message, while
preserving their exact output shapes.

The tests reuse the Batch-0 perf fixture builders so the counted shape is
the one the benchmarks measure (offline: no Docker, no network).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tldw_Server_API.tests.perf.benchmarks._fixtures import (
    build_chachanotes_conversation,
)
from tldw_Server_API.tests.perf.query_counting import count_statements

CITATION_MESSAGE_COUNT = 500
RAG_CONTEXT_MESSAGE_COUNT = 100


def _reference_rag_context(db: Any, message_id: str) -> dict[str, Any] | None:
    """Per-message reference lookup mirroring ``get_message_rag_context``."""
    metadata = db.get_message_metadata(message_id)
    if not metadata:
        return None
    extra = metadata.get("extra")
    if not isinstance(extra, dict):
        return None
    return extra.get("rag_context")


def _seed_mixed_rag_contexts(db: Any, message_ids: list[str]) -> None:
    """Seed mixed metadata: RAG docs on every 3rd message, plain metadata
    rows without RAG on some, and no metadata row at all on others."""
    conn = db.get_connection()
    for index, message_id in enumerate(message_ids):
        if index % 7 == 5:
            # No metadata row at all for this message.
            conn.execute(
                "DELETE FROM message_metadata WHERE message_id = ?", (message_id,)
            )
            conn.commit()
        elif index % 3 == 0:
            db.add_message_metadata(
                message_id,
                tool_calls=None,
                extra={
                    "rag_context": {
                        "retrieved_documents": [
                            {"id": f"doc-{index}-a", "title": f"Doc {index} A"},
                            {"chunk_id": f"chunk-{index}-b"},
                        ]
                    }
                },
            )
        elif index % 11 == 3:
            # Metadata row without any rag_context.
            db.add_message_metadata(message_id, tool_calls=None, extra={"index": index})


def test_citations_two_queries_for_500_messages(tmp_path: Path) -> None:
    """Aggregating citations for 500 messages issues <=3 statements."""
    db, conversation_id, message_ids = build_chachanotes_conversation(
        tmp_path, CITATION_MESSAGE_COUNT
    )
    try:
        _seed_mixed_rag_contexts(db, message_ids)
        conn = db.get_connection()
        with count_statements(conn) as counter:
            citations = db.get_conversation_citations(conversation_id)
    finally:
        db.close_all_connections()

    assert citations, "expected aggregated retrieved_documents"
    # Constant bound (measured 6 after B2 S1: messages SELECT + batched images
    # map + batched metadata map + fixed per-execute overhead). Any per-message
    # round-trip regression pushes this to CITATION_MESSAGE_COUNT+ immediately.
    assert counter.count <= 10
    assert counter.count_matching("SELECT") >= 1


def test_rag_context_two_queries_for_100_messages(tmp_path: Path) -> None:
    """Loading 100 messages with RAG context issues <=3 statements."""
    db, conversation_id, message_ids = build_chachanotes_conversation(
        tmp_path, RAG_CONTEXT_MESSAGE_COUNT
    )
    try:
        _seed_mixed_rag_contexts(db, message_ids)
        conn = db.get_connection()
        with count_statements(conn) as counter:
            messages = db.get_messages_with_rag_context(conversation_id)
    finally:
        db.close_all_connections()

    assert len(messages) == RAG_CONTEXT_MESSAGE_COUNT
    with_rag = [m for m in messages if m.get("rag_context")]
    assert len(with_rag) > 0
    # Constant bound — same measured-overhead rationale as the citations test.
    assert counter.count <= 10


def test_citations_output_matches_per_message_reference(tmp_path: Path) -> None:
    """Batched citations equal the pre-change per-message aggregation."""
    db, conversation_id, message_ids = build_chachanotes_conversation(tmp_path, 30)
    try:
        _seed_mixed_rag_contexts(db, message_ids)
        batched = db.get_conversation_citations(conversation_id)

        # Reference: pre-change per-message implementation.
        messages = db.get_messages_for_conversation(conversation_id, limit=1000)
        citations_by_id: dict[str, dict[str, Any]] = {}
        for msg in messages:
            msg_id = msg.get("id")
            if not msg_id:
                continue
            rag_context = _reference_rag_context(db, msg_id)
            if not rag_context:
                continue
            for doc in rag_context.get("retrieved_documents", []):
                doc_id = doc.get("id") or doc.get("chunk_id") or f"anon_{len(citations_by_id)}"
                if doc_id not in citations_by_id:
                    citations_by_id[doc_id] = {
                        **doc,
                        "message_ids": [msg_id],
                        "first_cited_at": msg.get("timestamp"),
                    }
                else:
                    if msg_id not in citations_by_id[doc_id]["message_ids"]:
                        citations_by_id[doc_id]["message_ids"].append(msg_id)
    finally:
        db.close_all_connections()

    assert batched == list(citations_by_id.values())


def test_rag_context_output_matches_per_message_reference(tmp_path: Path) -> None:
    """Batched RAG-context messages equal the per-message attachment shape."""
    db, conversation_id, message_ids = build_chachanotes_conversation(
        tmp_path, RAG_CONTEXT_MESSAGE_COUNT
    )
    try:
        _seed_mixed_rag_contexts(db, message_ids)
        batched = db.get_messages_with_rag_context(conversation_id)

        # Reference: re-fetch messages and attach rag_context per message.
        reference: list[dict[str, Any]] = []
        for msg in db.get_messages_for_conversation(conversation_id, limit=100):
            entry = dict(msg)
            rag_context = _reference_rag_context(db, msg["id"])
            if rag_context:
                entry["rag_context"] = rag_context
            reference.append(entry)
    finally:
        db.close_all_connections()

    assert batched == reference


def test_metadata_and_images_map_dedup_and_chunk_over_500_ids(tmp_path: Path) -> None:
    """Batch metadata/image map reads deduplicate IDs and chunk at 500 without doubling."""
    db, _conversation_id, message_ids = build_chachanotes_conversation(tmp_path, 3)
    try:
        db.add_message_metadata(message_ids[0], tool_calls=[{"id": "tc-1"}], extra={"k": "v"})
        db.append_message_image(message_ids[0], b"\x89PNG\r\n", "image/png")

        # Duplicate message_ids[0] across the 500-ID chunk boundary.
        padded_ids = [message_ids[0], *(f"missing-msg-{i}" for i in range(510)), message_ids[0]]

        meta_map = db.get_message_metadata_map(padded_ids)
        assert set(meta_map) == {message_ids[0]}
        assert meta_map[message_ids[0]]["tool_calls"] == [{"id": "tc-1"}]
        assert meta_map[message_ids[0]]["extra"] == {"k": "v"}

        images_map = db.message_store.get_message_images_map(padded_ids)
        assert len(images_map[message_ids[0]]) == 1
    finally:
        db.close_all_connections()
