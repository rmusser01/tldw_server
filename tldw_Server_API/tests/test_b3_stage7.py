"""Tests for Batch 3 Stage 7 (TASK-13515).

Two mechanical performance guards:

1. ``cluster_conversations_for_user`` loads a narrow projection (never full
   conversation rows) and writes cluster assignments with chunked batched
   ``UPDATE ... WHERE id IN (...)`` statements instead of one CAS update per
   conversation.
2. ``search_conversations`` accepts ``limit``/``offset`` kwargs; ``limit=k``
   returns exactly the first ``k`` rows of the unbounded result.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from tldw_Server_API.app.core.Chat.conversation_enrichment import (
    CLUSTER_ID_OPT_OUT,
    CLUSTER_ID_UNCLUSTERED,
    _cluster_id_for_label,
    cluster_conversations_for_user,
)
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.tests.perf.query_counting import count_statements

pytestmark = [pytest.mark.unit, pytest.mark.performance]

CLUSTER_WRITE_CHUNK = 500


@pytest.fixture
def chacha_db(tmp_path):
    db = CharactersRAGDB(
        db_path=str(tmp_path / "stage7_chacha.db"),
        client_id="1",
        owner_user_id="1",
    )
    try:
        yield db
    finally:
        db.close_all_connections()


def _add_labeled_conversations(db: CharactersRAGDB, count: int, label_for) -> list[str]:
    character_id = db.add_character_card(
        {
            "name": "Stage 7 Character",
            "description": "desc",
            "personality": "helpful",
            "system_prompt": "You are helpful.",
            "client_id": db.client_id,
        }
    )
    ids: list[str] = []
    for index in range(count):
        data: dict[str, Any] = {"character_id": character_id, "title": f"Conv {index}"}
        label = label_for(index)
        if label == CLUSTER_ID_OPT_OUT:
            data.update({"topic_label": "Special", "cluster_id": CLUSTER_ID_OPT_OUT})
        elif label is not None:
            data["topic_label"] = label
        ids.append(db.add_conversation(data))
    return ids


def test_clustering_projection_and_batched_writes(chacha_db, monkeypatch) -> None:
    total = 2 * CLUSTER_WRITE_CHUNK + 5  # 1005 rows -> 3 chunks for one full cluster
    opt_out_count = 5

    def label_for(index: int) -> str | None:
        if index < opt_out_count:
            return CLUSTER_ID_OPT_OUT
        if index >= total - 5:
            return None
        return "Billing Issues" if index % 2 == 0 else "Refund Requests"

    ids = _add_labeled_conversations(chacha_db, total, label_for)

    expected: dict[str, str] = {}
    for conv_id, label in zip(ids, (label_for(index) for index in range(total))):
        if label == CLUSTER_ID_OPT_OUT:
            expected[conv_id] = CLUSTER_ID_OPT_OUT
        elif label is None:
            expected[conv_id] = CLUSTER_ID_UNCLUSTERED
        else:
            expected[conv_id] = _cluster_id_for_label(label)

    # The per-row path refetched every conversation; the batched path must not.
    per_row_fetches = {"count": 0}
    original_get = chacha_db.get_conversation_by_id

    def counting_get(conversation_id):
        per_row_fetches["count"] += 1
        return original_get(conversation_id)

    monkeypatch.setattr(chacha_db, "get_conversation_by_id", counting_get)

    admission = chacha_db.capture_chat_write_admission()
    conn = chacha_db.get_connection()
    with count_statements(conn) as counter:
        result = cluster_conversations_for_user(chacha_db, admission=admission)

    statements = [statement.strip().upper() for statement in counter.statements]

    # Same id -> cluster assignments the per-row write path produced.
    got = {row["id"]: row["cluster_id"] for row in chacha_db.search_conversations(None)}
    assert got == expected
    assert result.updated_conversations == total - opt_out_count
    assert result.skipped_opt_out == opt_out_count
    assert result.clusters_written == 3  # billing + refund + unclustered

    # Allow the six fixed catalog and owner reads for admission in addition to
    # the existing projection and metadata budget. Reads stay bounded as the
    # number of conversations grows.
    assert counter.count_matching("SELECT") <= 16
    assert not any("SELECT C.*" in statement for statement in statements)
    assert not any(statement.startswith("SELECT * FROM CONVERSATIONS") for statement in statements)
    assert per_row_fetches["count"] == 0

    # Writes bounded: DISTINCT chunked UPDATE statements, ceil(changed/500) + 1
    # at most. (The pooled write path re-traces identical statements around its
    # data_version validation, so distinct texts are the true logical count.)
    cluster_updates = len({
        statement
        for statement in statements
        if statement.startswith("UPDATE CONVERSATIONS SET CLUSTER_ID")
    })
    assert cluster_updates <= math.ceil((total - opt_out_count) / CLUSTER_WRITE_CHUNK) + 1
    cluster_upserts = sum(
        1 for statement in statements if statement.startswith("INSERT INTO CONVERSATION_CLUSTERS")
    )
    assert cluster_upserts <= result.clusters_written

    # Idempotency preserved: rerunning issues no conversation UPDATEs.
    with count_statements(conn) as rerun_counter:
        rerun_result = cluster_conversations_for_user(chacha_db, admission=admission)
    assert rerun_result.updated_conversations == 0
    rerun_statements = {statement.strip().upper() for statement in rerun_counter.statements}
    assert not any(s.startswith("UPDATE CONVERSATIONS SET CLUSTER_ID") for s in rerun_statements)


def test_search_conversations_limit_and_offset_slice_unbounded(chacha_db) -> None:
    ids = _add_labeled_conversations(
        chacha_db,
        6,
        lambda index: f"Topic {index}",
    )

    unbounded = chacha_db.search_conversations(None)
    assert len(unbounded) == 6

    limited = chacha_db.search_conversations(None, limit=3)
    assert limited == unbounded[:3]

    paged = chacha_db.search_conversations(None, limit=2, offset=2)
    assert paged == unbounded[2:4]

    # conversations_fts indexes title only (not topic_label).
    fts_limited = chacha_db.search_conversations("Conv", limit=2)
    assert len(fts_limited) == 2
    assert {row["id"] for row in fts_limited} <= set(ids)
