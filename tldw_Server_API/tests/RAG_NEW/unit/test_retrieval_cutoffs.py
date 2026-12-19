"""Selection and fusion must apply cutoffs to a stable eligible ranking."""

from pathlib import Path

import pytest

from tldw_Server_API.app.core.DB_Management.chacha.selected_notes import read_selected_notes
from tldw_Server_API.app.core.DB_Management.ChaChaNotes_DB import CharactersRAGDB
from tldw_Server_API.app.core.RAG.rag_service.database_retrievers import (
    MediaDBRetriever,
    NotesDBRetriever,
    RetrievalConfig,
)
from tldw_Server_API.app.core.RAG.rag_service.types import Document


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter", [False, True])
async def test_missing_and_deleted_notes_do_not_consume_limit(tmp_path: Path, adapter: bool):
    path = tmp_path / "ChaChaNotes.db"
    db = CharactersRAGDB(path, client_id="selected-notes")
    try:
        deleted = db.add_note("Alpha", "alpha")
        db.soft_delete_note(deleted, expected_version=1)
        first = db.add_note("Beta", "beta")
        best = db.add_note("Alpha", "alpha")
        retriever = NotesDBRetriever(str(path), RetrievalConfig(max_results=1), chacha_db=db if adapter else None)
        docs = await retriever.retrieve("alpha", allowed_note_ids=["missing", deleted, first, best])
        assert [(doc.metadata["note_id"], doc.score) for doc in docs] == [(best, 1.5)]
    finally:
        db.close_all_connections()


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter", [False, True])
@pytest.mark.parametrize("limit", [1, 3])
async def test_notebook_and_stable_request_order_across_batches(tmp_path, monkeypatch, adapter, limit):
    calls = []
    rows = {
        "other": {"id": "other", "title": "alpha", "content": "alpha", "notebook_id": 9},
        "first": {"id": "first", "title": "alpha", "notebook_id": 7},
        "later": {"id": "later", "title": "alpha", "notebook_id": 7},
        "best": {"id": "best", "title": "alpha", "content": "alpha", "notebook_id": 7},
    }

    class Notes:
        def get_notes_by_ids(self, ids, include_deleted=False):
            assert not include_deleted
            calls.append(list(ids))
            return [rows[key] for key in reversed(ids) if key in rows]

    def execute(sql, params):
        assert "notebook_id" in sql
        assert params[-1] == 7
        return [r for r in Notes().get_notes_by_ids(params[:-1]) if r["notebook_id"] == 7]

    retriever = NotesDBRetriever(
        str(tmp_path / "selection.db"), RetrievalConfig(max_results=limit), chacha_db=Notes() if adapter else None
    )
    monkeypatch.setattr(retriever, "_execute_query", execute)
    ids = ["other", "first", "later", "first", *[str(i) for i in range(1200)], "best", "best"]
    docs = await retriever.retrieve("alpha", notebook_id=7, allowed_note_ids=ids)
    assert [doc.metadata["note_id"] for doc in docs] == ["best", "first", "later"][:limit]
    assert [len(call) for call in calls] == [500, 500, 204]
    assert [key for call in calls for key in call] == list(dict.fromkeys(ids))


@pytest.mark.parametrize(
    "alpha,limit,expected",
    [
        (0.5, 1, ["z"]),
        (0.5, 4, ["z", "a", "y", "b"]),
        # With two slots, preserve the leader of each nonzero lane in weighted order.
        (0.9, 2, ["a", "z"]),
        (0.9, 3, ["a", "b", "z"]),
        (1.0, 2, ["a", "b"]),
    ],
)
def test_hybrid_ties_use_fts_then_vector_input_order(alpha, limit, expected):
    retriever = MediaDBRetriever.__new__(MediaDBRetriever)
    retriever.config = RetrievalConfig(max_results=limit)
    fts = [Document(k, "fts", {}) for k in ("z", "y")]
    vector = [Document(k, "vector", {}) for k in ("a", "b")]
    result = retriever._reciprocal_rank_fusion(fts, vector, alpha=alpha)
    assert [doc.id for doc in result] == expected
    assert result[0].score == pytest.approx(max(alpha, 1 - alpha) / 61)


def test_hybrid_overlap_combines_scores_and_keeps_first_payload():
    retriever = MediaDBRetriever.__new__(MediaDBRetriever)
    retriever.config = RetrievalConfig(max_results=1)
    fts = [Document("a", "first", {})]
    vector = [Document("b", "other", {}), Document("a", "second", {})]
    result = retriever._reciprocal_rank_fusion(fts, vector, alpha=0.7)
    assert result[0] is fts[0]
    assert result[0].score == pytest.approx(0.3 / 61 + 0.7 / 62)


def test_local_query_rejects_unbounded_batches_before_reading():
    def unexpected_read(sql, params):
        pytest.fail("invalid batches must not reach SQLite")

    assert read_selected_notes(unexpected_read, [], None) == []
    with pytest.raises(ValueError, match="parameter budget"):
        read_selected_notes(unexpected_read, ["id"] * 501, None)
