"""Public contracts and query bounds for the optional SQLite feedback system."""

import sqlite3
from datetime import datetime, timedelta

import pytest

from tldw_Server_API.app.core.RAG.rag_service.feedback_system import FeedbackSystem


def insert_rows(system, rows):
    with sqlite3.connect(system.store.db_path) as conn:
        conn.executemany(
            "INSERT INTO feedback (id, query, document_id, user_id, feedback_type, value, timestamp) "
            "VALUES (?, ?, ?, 'user', ?, ?, ?)",
            rows,
        )


@pytest.mark.parametrize(
    ("lower", "upper", "count", "queries", "mean", "top"),
    [
        (None, None, 4, 3, 3, ["expired", "in", "later"]),
        (2, None, 3, 2, 2, ["in", "later"]),
        (None, 2, 3, 2, 4, ["expired", "in"]),
        (2, 2, 2, 1, 3, ["in"]),
        (5, 6, 0, 0, 0, []),
    ],
)
def test_statistics_apply_inclusive_bounds_to_every_aggregate(tmp_path, lower, upper, count, queries, mean, top):
    system = FeedbackSystem(str(tmp_path / "feedback.db"), user_id="user")

    def day(n):
        return datetime(2020, 1, n)

    insert_rows(
        system,
        [
            (str(i), query, query, kind, value, day(n).isoformat())
            for i, (query, kind, value, n) in enumerate(
                [
                    ("expired", "relevance", "5", 1),
                    ("in", "relevance", "3", 2),
                    ("in", "click", "1", 2),
                    ("later", "relevance", "1", 3),
                ]
            )
        ],
    )
    stats = system.get_statistics(day(lower) if lower else None, day(upper) if upper else None)
    assert stats["overall"] == {
        "total_feedback": count,
        "unique_queries": queries,
        "unique_documents": queries,
        "unique_users": int(bool(count)),
    }
    assert stats["by_type"] == ({"click": 1, "relevance": count - 1} if count else {})
    assert stats["avg_relevance"] == mean
    assert [row["query"] for row in stats.get("top_queries", [])] == top
    assert ("top_queries" in stats) == bool(count)


def test_rerank_reads_each_window_once_and_preserves_weights(tmp_path, monkeypatch):
    system = FeedbackSystem(str(tmp_path / "feedback.db"), user_id="user")
    ids = [str(i) for i in range(50)]
    start = datetime(2020, 1, 1)
    rows = [
        (f"{doc}-{j}", "other", doc, "relevance", "1" if j == 0 else "3", (start + timedelta(seconds=j)).isoformat())
        for doc in ids
        for j in range(102)
    ]
    rows += [
        (f"q{j}", "wanted", "0", "relevance", value, (start + timedelta(days=j + 1)).isoformat())
        for j, value in enumerate(["5", "bad"])
    ]
    insert_rows(system, rows)
    expected = {
        doc: 0.5 + (0.7 * system.analyzer.calculate_document_score(doc) + 0.3 * (1.0 if doc == "0" else 0.5))
        for doc in ids
    }
    reads, connections = [], []
    connect = sqlite3.connect

    def trace(*args, **kwargs):
        conn = connect(*args, **kwargs)
        connections.append(conn)
        conn.set_trace_callback(reads.append)
        return conn

    monkeypatch.setattr(sqlite3, "connect", trace)
    result = system.apply_feedback_reranking("wanted", [{"id": doc, "score": 1} for doc in ids])
    assert [doc["id"] for doc in result] == ids
    assert {doc["id"]: doc["score"] for doc in result} == expected
    assert len(connections) <= 2
    assert len([s for s in reads if s.lstrip().upper().startswith(("SELECT", "WITH"))]) == 2


def test_query_window_precedes_relevance_filter_and_candidate_batching(tmp_path):
    system = FeedbackSystem(str(tmp_path / "feedback.db"), user_id="user")
    instant = datetime(2020, 1, 1)
    rows = [("old", "query", "1", "relevance", "5", instant.isoformat())]
    rows.extend(
        (f"c{i}", "query", "other", "click", "1", (instant + timedelta(seconds=1)).isoformat()) for i in range(100)
    )
    insert_rows(system, rows)
    candidates = [str(i) for i in range(220)] + ["1"]
    weights = system.analyzer.get_reranking_weights("query", candidates)
    assert list(weights) == candidates[:-1]
    assert weights["1"] == 0.5 + (0.7 + 0.3 * 0.5)
    assert weights["219"] == 1.0
    assert system.apply_feedback_reranking("query", [{"id": 1, "score": 1}])[0]["score"] == weights["1"]


def test_unfiltered_empty_store_and_click_only_statistics(tmp_path):
    system = FeedbackSystem(str(tmp_path / "feedback.db"), user_id="user")
    assert system.get_statistics()["overall"]["total_feedback"] == 0
    insert_rows(system, [("1", "q", "d", "click", "1", datetime.now().isoformat())])
    assert system.get_statistics()["top_queries"] == []
    assert "top_queries" not in system.store.get_aggregated_stats()
