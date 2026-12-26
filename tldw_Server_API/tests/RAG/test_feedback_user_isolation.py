"""Isolate feedback even when accounts use the same SQLite file."""

from types import SimpleNamespace

import pytest

from tldw_Server_API.app.core.RAG.rag_service.feedback_system import (
    FeedbackEntry,
    FeedbackType,
    collect_feedback,
    get_feedback_system,
)


def test_shared_feedback_reads_scores_and_writes_are_scoped(tmp_path):
    path = str(tmp_path / "shared.db")
    a = get_feedback_system(path, user_id="7")
    b = get_feedback_system(path, user_id="8")
    entry = FeedbackEntry("same", "private", "doc", "7", FeedbackType.RELEVANCE, 5)
    assert a.store.add_feedback(entry)
    assert not b.store.add_feedback(entry)
    entry.user_id = "8"
    assert not b.store.add_feedback(entry)
    assert not b.store.get_feedback_for_query("private")
    assert not b.store.get_document_feedback("doc")
    assert a.store.get_document_feedback_batch(["doc"]) and not b.store.get_document_feedback_batch(["doc"])
    assert not b.analyzer.identify_poor_performers(threshold=2, min_feedback=1)
    assert b.get_statistics()["overall"]["total_feedback"] == 0
    assert a.get_statistics()["top_queries"][0]["query"] == "private"
    assert a.store.get_feedback_for_query("private", FeedbackType.RELEVANCE)[0]["user_id"] == "7"
    other = get_feedback_system(str(tmp_path / "other.db"), user_id="7")
    assert not other.store.get_document_feedback("doc")


@pytest.mark.asyncio
async def test_feedback_pipeline_uses_context_identity(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    context = SimpleNamespace(
        user_id="7",
        query="search",
        config={"feedback": {"enabled": True}},
        metadata={"feedback": {"user_id": "8", "document_id": "doc", "value": True}},
    )
    await collect_feedback(context)
    assert get_feedback_system(user_id="7").store.get_document_feedback("doc")
    assert not get_feedback_system(user_id="8").store.get_document_feedback("doc")
